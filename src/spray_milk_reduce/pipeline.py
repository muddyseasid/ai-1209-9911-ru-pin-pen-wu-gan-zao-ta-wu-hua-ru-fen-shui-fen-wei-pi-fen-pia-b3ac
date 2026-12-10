"""End-to-end spray-dryer moisture reduction, WAL checkpoint, and rollback pipeline."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Sequence

from spray_milk_reduce.atomizer_run_feed.contracts import (
    FeedWindowPolicy,
    SpraySample,
)
from spray_milk_reduce.atomizer_run_feed.service import AtomizerFeedService
from spray_milk_reduce.dairy_snap_wal.contracts import (
    DairyRuleVersion,
    VersionConflictError,
)
from spray_milk_reduce.dairy_snap_wal.service import DairySnapWalStore
from spray_milk_reduce.inlet_temp_accum.service import InletTempAccumService
from spray_milk_reduce.powder_humid_norm.service import PowderHumidNormService
from spray_milk_reduce.reading_quality_guard import ReadingQualityGuardService
from spray_milk_reduce.scorch_drift_fence import (
    RingQuarantineManager,
    ScorchDriftFenceService,
)
from spray_milk_reduce.spray_order_bench.service import SprayOrderBenchService
from spray_milk_reduce.tower_ring_reduce.service import TowerRingReduceService

_CKPT_RING = "tower_ring_state"
_CKPT_GRAD = "temp_control_state"
_CKPT_QUARANTINE = "quarantine_state"
_CKPT_GUARD = "reading_guard_state"
_CKPT_COUNTERS = "pipeline_counters"
_MAX_CACHED_BATCHES = 256


@dataclass(frozen=True, slots=True)
class PipelineRunResult:
    """Structured diagnostic output produced by processing a tower batch."""

    batch_key: str
    rule_version: int
    idempotent_replay: bool
    checkpoint_digest: str
    snapshot_id: int
    watermark_ms: int
    received_count: int
    valid_count: int
    isolated_count: int
    ring_summaries: dict[str, dict[str, Any]]
    grad_step: dict[str, Any] | None
    drift_report: dict[str, Any]
    scorch_disposition: dict[str, Any]
    reading_quality: dict[str, Any]
    quarantined_ring_zones: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "rule_version": self.rule_version,
            "idempotent_replay": self.idempotent_replay,
            "checkpoint_digest": self.checkpoint_digest,
            "snapshot_id": self.snapshot_id,
            "watermark_ms": self.watermark_ms,
            "received_count": self.received_count,
            "valid_count": self.valid_count,
            "isolated_count": self.isolated_count,
            "ring_summaries": self.ring_summaries,
            "grad_step": self.grad_step,
            "drift_report": self.drift_report,
            "scorch_disposition": self.scorch_disposition,
            "reading_quality": self.reading_quality,
            "quarantined_ring_zones": list(self.quarantined_ring_zones),
        }


class SprayMilkPipeline:
    """Coordinates all domain modules with active rule-version propagation.

    The pipeline serializes mutating operations behind a reentrant lock so
    concurrent HTTP reporting behaves exactly like sequential ingestion, and
    persists streaming component checkpoints inside the WAL transaction so a
    process restart resumes with state identical to a continuous run.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        recovery_threshold: int = 3,
    ) -> None:
        self._lock = threading.RLock()
        self._store = DairySnapWalStore(db_path=db_path)
        active = self._store.get_active_rule()
        self._feed = AtomizerFeedService()
        self._guard = ReadingQualityGuardService(norm_service=PowderHumidNormService())
        self._reducer = TowerRingReduceService(rule_version=active.rule_version)
        self._grad = InletTempAccumService(rule_version=active.rule_version)
        self._fence = ScorchDriftFenceService()
        self._quarantine = RingQuarantineManager(
            fence=self._fence, recovery_threshold=recovery_threshold
        )
        self._bench = SprayOrderBenchService()
        self._idempotent_replay_count = 0
        self._retraction_count = 0
        self._committed_batches: "OrderedDict[str, tuple[int, tuple[SpraySample, ...]]]" = (
            OrderedDict()
        )
        self._restore_checkpoints()

    # ------------------------------------------------------------------
    # Checkpoint persistence and restart resume
    # ------------------------------------------------------------------

    def _restore_checkpoints(self) -> None:
        ring_ckpt = self._store.get_runtime_checkpoint(_CKPT_RING)
        if ring_ckpt is not None:
            self._reducer.load_checkpoint(ring_ckpt)
        grad_ckpt = self._store.get_runtime_checkpoint(_CKPT_GRAD)
        if grad_ckpt is not None:
            self._grad.load_checkpoint(grad_ckpt)
        q_ckpt = self._store.get_runtime_checkpoint(_CKPT_QUARANTINE)
        if q_ckpt is not None:
            self._quarantine.load_snapshot(q_ckpt)
        guard_ckpt = self._store.get_runtime_checkpoint(_CKPT_GUARD)
        if guard_ckpt is not None:
            self._guard.load_checkpoint(guard_ckpt)
        counters = self._store.get_runtime_checkpoint(_CKPT_COUNTERS)
        if counters is not None:
            self._idempotent_replay_count = int(counters.get("idempotent_replay_count", 0))
            self._retraction_count = int(counters.get("retraction_count", 0))

    def _persist_runtime_checkpoints(self) -> None:
        rule_version = self._store.get_active_rule().rule_version
        self._store.upsert_runtime_checkpoint(
            _CKPT_RING, rule_version, self._reducer.export_checkpoint()
        )
        self._store.upsert_runtime_checkpoint(
            _CKPT_GRAD, rule_version, self._grad.export_checkpoint()
        )
        self._store.upsert_runtime_checkpoint(
            _CKPT_QUARANTINE, rule_version, self._quarantine.snapshot()
        )
        self._store.upsert_runtime_checkpoint(
            _CKPT_GUARD, rule_version, self._guard.export_checkpoint()
        )
        self._store.upsert_runtime_checkpoint(
            _CKPT_COUNTERS,
            rule_version,
            {
                "idempotent_replay_count": self._idempotent_replay_count,
                "retraction_count": self._retraction_count,
            },
        )

    def _latest_snapshot_id(self, batch_key: str) -> int:
        snap = self._store.get_latest_snapshot()
        if snap is not None and snap.batch_key == batch_key:
            return snap.snapshot_id
        return 0

    @property
    def store(self) -> DairySnapWalStore:
        return self._store

    def active_rule(self) -> DairyRuleVersion:
        return self._store.get_active_rule()

    def register_rule(self, rule: DairyRuleVersion, activate: bool = True) -> DairyRuleVersion:
        """Register a new calibration rule version and propagate to downstream modules."""
        with self._lock:
            registered = self._store.register_rule_version(rule, activate=activate)
            if activate:
                self._propagate_rule_switch(registered)
            return registered

    def rollback_to_version(self, target_version: int) -> dict[str, Any]:
        """Switch or roll back active rule version and isolate stale accumulators."""
        with self._lock:
            restored = self._store.activate_rule_version(target_version)
            isolated = self._propagate_rule_switch(restored)
            self._store.begin_commit()
            try:
                self._persist_runtime_checkpoints()
                self._store.commit_tx()
            except Exception:
                self._store.rollback_tx()
                raise
            return {
                "active_rule": restored.to_dict(),
                "stale_accumulator_isolated": isolated,
                "temp_control_state": self._grad.get_state().to_dict(),
            }

    def _propagate_rule_switch(self, rule: DairyRuleVersion) -> bool:
        self._reducer.reset_for_rule(rule)
        self._quarantine.reset_for_rule(rule)
        self._guard.reset()
        self._committed_batches.clear()
        return self._grad.isolate_for_rule_switch(rule)

    def ingest_batch(
        self,
        batch_key: str,
        samples: Sequence[SpraySample],
        watermark_ms: int,
        expected_rule_version: int | None = None,
        max_lateness_ms: int = 60_000,
    ) -> PipelineRunResult:
        """Execute full spray-dryer batch alignment, scorch fencing, and WAL commit."""
        with self._lock:
            active = self._store.get_active_rule()
            target_ver = (
                active.rule_version if expected_rule_version is None else expected_rule_version
            )
            if target_ver != active.rule_version:
                raise VersionConflictError(target_ver, active.rule_version)

            policy = FeedWindowPolicy(
                watermark_ms=watermark_ms,
                max_lateness_ms=max_lateness_ms,
            )
            filtered = self._feed.filter_and_order(batch_key, samples, policy)
            guarded_batch = self._guard.guard_batch(
                batch_key, filtered.valid_samples, active
            )
            received_count = (
                filtered.summary.total_received if filtered.summary else len(samples)
            )

            # Idempotent replay short-circuits before any state mutation so the
            # quarantine lifecycle, accumulators, and counters stay untouched.
            existing = self._store.find_commit(batch_key)
            if existing is not None:
                self._idempotent_replay_count += 1
                self._store.begin_commit()
                try:
                    self._store.upsert_runtime_checkpoint(
                        _CKPT_COUNTERS,
                        active.rule_version,
                        {
                            "idempotent_replay_count": self._idempotent_replay_count,
                            "retraction_count": self._retraction_count,
                        },
                    )
                    self._store.commit_tx()
                except Exception:
                    self._store.rollback_tx()
                    raise
                current_out = self._reducer.current_output(
                    excluded_ring_zones=self._quarantine.quarantined_rings()
                )
                drift = self._fence.last_report()
                return PipelineRunResult(
                    batch_key=batch_key,
                    rule_version=existing.rule_version,
                    idempotent_replay=True,
                    checkpoint_digest=existing.payload_digest,
                    snapshot_id=self._latest_snapshot_id(batch_key),
                    watermark_ms=watermark_ms,
                    received_count=received_count,
                    valid_count=len(filtered.valid_samples),
                    isolated_count=len(filtered.isolated_records),
                    ring_summaries={
                        z: s.to_dict() for z, s in current_out.ring_summaries.items()
                    },
                    grad_step=self._grad.get_state().to_dict(),
                    drift_report=drift.to_dict() if drift else {},
                    scorch_disposition={
                        "batch_key": batch_key,
                        "rule_version": active.rule_version,
                        "recovery_threshold": self._quarantine.recovery_threshold,
                        "quarantined_rings": list(
                            self._quarantine.quarantined_rings()
                        ),
                        "newly_quarantined": [],
                        "recovered": [],
                        "ring_states": {
                            z: st.to_dict()
                            for z, st in self._quarantine.current_states().items()
                        },
                    },
                    reading_quality=guarded_batch.quality_report.to_dict(),
                    quarantined_ring_zones=self._quarantine.quarantined_rings(),
                )

            guarded_samples = guarded_batch.samples
            # A latch confirmed on this batch erases pre-confirmation history
            # from both cumulative views; leaf masking then keeps the field
            # out of every subsequent shard, in all ingestion modes.
            for ring_zone, field_name in self._guard.stuck_events():
                self._reducer.zero_ring_field(ring_zone, field_name)
            stuck_fields = self._guard.latched_fields()

            # Per-batch reduction drives the scorch fence and recovery
            # hysteresis: a healthy batch reflects current sensor behaviour
            # without being diluted by historical scorched powder. The
            # cumulative global state below keeps split/shuffled ingestion
            # numerically equivalent to whole-batch processing.
            batch_reduction = self._reducer.reduce_batch(
                guarded_samples, active, stuck_fields=stuck_fields
            )
            drift_report, decision = self._quarantine.evaluate(
                batch_key, batch_reduction, active
            )
            quarantined = decision.quarantined_rings

            # Maintain the unfenced cumulative view for restart checkpoints and
            # order-invariant auditing (all rings, including isolated ones).
            self._reducer.apply_global_shard(
                batch_key, guarded_samples, active, stuck_fields=stuck_fields
            )

            # Single atomic WAL transaction: batch row + snapshot + samples +
            # runtime checkpoints commit together or not at all. In-memory
            # streaming state is rebuilt from the persisted checkpoints on a
            # version-conflict rollback so it can never diverge from the WAL.
            self._store.begin_commit()
            try:
                commit = self._store.commit_ring_batch(
                    batch_key=batch_key,
                    expected_rule_version=target_ver,
                    sample_count=batch_reduction.total_valid_count
                    - sum(
                        batch_reduction.ring_summaries[z].count for z in quarantined
                    ),
                    watermark_ms=watermark_ms,
                    ring_summary=self._reducer.current_output(
                        excluded_ring_zones=quarantined
                    ).to_summary_dict(),
                    external_tx=True,
                )

                # Effective write excludes quarantined rings: their scorched
                # powder must not enter moisture summaries or temperature control.
                updated_out = self._reducer.apply_streaming_shard(
                    batch_key, guarded_samples, active,
                    excluded_ring_zones=quarantined,
                    stuck_fields=stuck_fields,
                )
                grad_report = self._grad.apply_full_step(updated_out, active)
                drift_report = self._fence.evaluate_reduction(updated_out, active)

                self._store.save_batch_samples(
                    batch_key,
                    active.rule_version,
                    [s.to_dict() for s in filtered.valid_samples],
                )
                self._persist_runtime_checkpoints()
                self._store.commit_tx()
            except VersionConflictError:
                self._store.rollback_tx()
                self._restore_checkpoints()
                raise
            except Exception:
                self._store.rollback_tx()
                self._restore_checkpoints()
                raise

            self._committed_batches[batch_key] = (
                active.rule_version,
                filtered.valid_samples,
            )
            while len(self._committed_batches) > _MAX_CACHED_BATCHES:
                self._committed_batches.popitem(last=False)

            return PipelineRunResult(
                batch_key=batch_key,
                rule_version=commit.rule_version,
                idempotent_replay=False,
                checkpoint_digest=commit.digest,
                snapshot_id=commit.snapshot_id,
                watermark_ms=watermark_ms,
                received_count=received_count,
                valid_count=len(filtered.valid_samples),
                isolated_count=len(filtered.isolated_records),
                ring_summaries={z: s.to_dict() for z, s in updated_out.ring_summaries.items()},
                grad_step=grad_report.last_step.to_dict() if grad_report.last_step else None,
                drift_report=drift_report.to_dict(),
                scorch_disposition=decision.to_dict(),
                reading_quality=guarded_batch.quality_report.to_dict(),
                quarantined_ring_zones=quarantined,
            )

    def retract_batch(self, batch_key: str) -> dict[str, Any]:
        """Retract a previously committed late shard from streaming state and WAL."""
        with self._lock:
            entry = self._committed_batches.get(batch_key)
            active = self._store.get_active_rule()
            if entry is None:
                raw_dicts = self._store.load_batch_samples(batch_key)
                if not raw_dicts:
                    raise KeyError(f"Unknown or uncached batch_key: {batch_key}")
                raw_valid = tuple(SpraySample.from_dict(d) for d in raw_dicts)
            else:
                batch_ver, raw_valid = entry
                if batch_ver != active.rule_version:
                    raise VersionConflictError(batch_ver, active.rule_version)
            quarantined = self._quarantine.quarantined_rings()
            guarded = self._guard.guard_batch(
                batch_key, raw_valid, active, mutate=False
            )
            res = self._reducer.retract_shard(
                batch_key,
                guarded.samples,
                active,
                excluded_ring_zones=quarantined,
                stuck_fields=self._guard.latched_fields(),
            )
            self._store.begin_commit()
            try:
                self._store.mark_batch_retracted(batch_key, external_tx=True)
                self._store.delete_batch_samples(batch_key)
                self._retraction_count += 1
                self._persist_runtime_checkpoints()
                self._store.commit_tx()
            except Exception:
                self._store.rollback_tx()
                self._restore_checkpoints()
                raise
            self._committed_batches.pop(batch_key, None)
            return {
                "retracted_batch_key": batch_key,
                "retracted_count": res.retracted_count,
                "rule_version": active.rule_version,
                "ring_summaries": {
                    z: s.to_dict() for z, s in res.updated_output.ring_summaries.items()
                },
            }

    def get_state(self) -> dict[str, Any]:
        """Return consolidated active rule, ring summaries, gradient, and drift state."""
        with self._lock:
            active = self._store.get_active_rule()
            quarantined = self._quarantine.quarantined_rings()
            out = self._reducer.current_output(excluded_ring_zones=quarantined)
            snap = self._store.get_latest_snapshot(active.rule_version)
            drift = self._fence.last_report()
            return {
                "active_rule": active.to_dict(),
                "tower_reduction": out.to_summary_dict(),
                "temp_control_state": self._grad.get_state().to_dict(),
                "last_drift_report": drift.to_dict() if drift else None,
                "latest_snapshot": snap.to_dict() if snap else None,
                "quarantine_state": {
                    z: st.to_dict() for z, st in self._quarantine.current_states().items()
                },
                "quarantined_ring_zones": list(quarantined),
            }

    def get_audit(self, limit: int = 20) -> dict[str, Any]:
        """Return WAL commit audit log, replay/retraction counters, and rule version."""
        with self._lock:
            commits = self._store.list_commits(limit=limit)
            return {
                "active_rule_version": self._store.get_active_rule().rule_version,
                "commit_count": len(commits),
                "idempotent_replay_count": self._idempotent_replay_count,
                "retraction_count": self._retraction_count,
                "commits": [c.to_dict() for c in commits],
            }

    def run_parity_check(
        self, samples: Sequence[SpraySample], watermark_ms: int
    ) -> dict[str, Any]:
        """Run 5-way order/partition parity verification under the active rule."""
        with self._lock:
            active = self._store.get_active_rule()
            return self._bench.verify_five_way_parity(
                samples, active, watermark_ms=watermark_ms
            ).to_dict()

    def close(self) -> None:
        with self._lock:
            self._store.close()
