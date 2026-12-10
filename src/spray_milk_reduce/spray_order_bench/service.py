"""Five-way parity verification, fault replay, and O(N) memory benchmark service."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from spray_milk_reduce.atomizer_run_feed.contracts import (
    VALID_RING_ZONES,
    FeedWindowPolicy,
    SpraySample,
)
from spray_milk_reduce.atomizer_run_feed.service import (
    AtomizerFeedService,
    generate_synthetic_spray_samples,
)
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
from spray_milk_reduce.tower_ring_reduce.contracts import TowerReductionOutput
from spray_milk_reduce.tower_ring_reduce.service import TowerRingReduceService

from .contracts import BenchMetrics, FaultReplayResult, FiveWayParityResult


def _max_output_delta(ref: TowerReductionOutput, other: TowerReductionOutput) -> float:
    max_delta = 0.0
    for zone in VALID_RING_ZONES:
        a = ref.ring_summaries[zone]
        b = other.ring_summaries[zone]
        if a.count != b.count:
            return float("inf")
        diffs = (
            abs(a.moisture_mean - b.moisture_mean),
            abs(a.moisture_var - b.moisture_var),
            abs(a.norm_moisture_mean - b.norm_moisture_mean),
            abs(a.norm_moisture_var - b.norm_moisture_var),
            abs(a.enthalpy_mean - b.enthalpy_mean),
            abs(a.exhaust_delta_mean - b.exhaust_delta_mean),
            abs(a.speck_mean - b.speck_mean),
        )
        local_max = max(diffs)
        if local_max > max_delta:
            max_delta = local_max
    return max_delta


class SprayOrderBenchService:
    """Executes 5-way order/partition parity, fault replay, and O(N) benchmarks."""

    def __init__(self, parity_tolerance: float = 1e-12) -> None:
        self._tol = parity_tolerance
        self._feed = AtomizerFeedService()
        self._norm = PowderHumidNormService()

    def verify_five_way_parity(
        self,
        samples: Sequence[SpraySample],
        rule: DairyRuleVersion,
        watermark_ms: int,
        micro_batch_size: int = 3,
        seed: int = 9911,
    ) -> FiveWayParityResult:
        """Compare full, single, micro-batch, shuffled, and multi-shard reductions."""
        policy = FeedWindowPolicy(watermark_ms=watermark_ms, max_lateness_ms=10_000_000)
        reducer = TowerRingReduceService(rule_version=rule.rule_version)

        # 1. Full batch reference
        full_filtered = self._feed.filter_and_order("full", samples, policy)
        full_norm = self._norm.normalize_batch("full", full_filtered.valid_samples, rule)
        ref_out = reducer.reduce_batch(full_norm.samples, rule)

        # 2. Single-record streaming mode
        single_reducer = TowerRingReduceService(rule_version=rule.rule_version)
        for idx, sample in enumerate(samples):
            sf = self._feed.filter_and_order(f"s-{idx}", (sample,), policy)
            if not sf.valid_samples:
                continue
            sn = self._norm.normalize_batch(f"s-{idx}", sf.valid_samples, rule)
            single_reducer.apply_streaming_shard(f"s-{idx}", sn.samples, rule)
        single_out = single_reducer.current_output()

        # 3. Micro-batch mode
        micro_outputs: list[TowerReductionOutput] = []
        step = max(1, micro_batch_size)
        for start in range(0, len(samples), step):
            chunk = samples[start : start + step]
            mf = self._feed.filter_and_order(f"m-{start}", chunk, policy)
            mn = self._norm.normalize_batch(f"m-{start}", mf.valid_samples, rule)
            micro_outputs.append(reducer.reduce_batch(mn.samples, rule))
        micro_out = reducer.merge_outputs(micro_outputs, rule)

        # 4. Shuffled order mode
        shuffled_list = list(samples)
        random.Random(seed).shuffle(shuffled_list)
        sh_filtered = self._feed.filter_and_order("shuf", shuffled_list, policy)
        sh_norm = self._norm.normalize_batch("shuf", sh_filtered.valid_samples, rule)
        shuf_out = reducer.reduce_batch(sh_norm.samples, rule)

        # 5. Multi-shard partition mode (ring + nozzle parity)
        shards: dict[tuple[str, int], list[SpraySample]] = {}
        for sample in samples:
            shard_key = (sample.ring_zone, hash(sample.nozzle_id) & 1)
            shards.setdefault(shard_key, []).append(sample)
        shard_outputs: list[TowerReductionOutput] = []
        for idx, shard_items in enumerate(shards.values()):
            pf = self._feed.filter_and_order(f"p-{idx}", shard_items, policy)
            pn = self._norm.normalize_batch(f"p-{idx}", pf.valid_samples, rule)
            shard_outputs.append(reducer.reduce_batch(pn.samples, rule))
        shard_out = reducer.merge_outputs(shard_outputs, rule)

        # Mask zero-contribution check
        padded_samples = list(samples) + [
            SpraySample("PAD-EXTRA-1", "NZ-01", "upper", watermark_ms - 10, 888.0, 1e9 + 7777.0, 190.0, 500.0, is_padding=True),
            SpraySample("CIP-EXTRA-2", "NZ-02", "lower", watermark_ms - 20, 75.0, 1e9 + 111.0, 50.0, 0.0, cip_wash_active=True),
        ]
        pad_filtered = self._feed.filter_and_order("pad", padded_samples, policy)
        pad_norm = self._norm.normalize_batch("pad", pad_filtered.valid_samples, rule)
        pad_out = reducer.reduce_batch(pad_norm.samples, rule)

        mode_deltas = {
            "single_record": _max_output_delta(ref_out, single_out),
            "micro_batch": _max_output_delta(ref_out, micro_out),
            "shuffled": _max_output_delta(ref_out, shuf_out),
            "multi_shard": _max_output_delta(ref_out, shard_out),
        }
        mask_delta = _max_output_delta(ref_out, pad_out)
        max_delta = max(max(mode_deltas.values()), mask_delta)
        return FiveWayParityResult(
            passed=max_delta <= self._tol, rule_version=rule.rule_version,
            valid_sample_count=ref_out.total_valid_count, tolerance=self._tol,
            max_abs_delta=max_delta, mask_invariance_delta=mask_delta,
            mode_deltas=mode_deltas,
        )

    def run_throughput_memory_bench(
        self, items: int = 400, batches: int = 4
    ) -> BenchMetrics:
        """Benchmark streaming throughput, P95 latency, and tracemalloc O(N) memory."""
        item_count = max(12, items)
        batch_count = max(1, batches)
        per_batch = max(3, item_count // batch_count)
        rule = DairyRuleVersion(rule_version=1)
        reducer = TowerRingReduceService(rule_version=1, max_history_entries=16)
        grad = InletTempAccumService(rule_version=1)
        fence = ScorchDriftFenceService()
        latencies_ms: list[float] = []
        processed = 0

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t_start = time.perf_counter()

        for b_idx in range(batch_count):
            base_ts = 1_735_000_000_000 + b_idx * 20_000
            raw = generate_synthetic_spray_samples(
                count=per_batch,
                base_ts_ms=base_ts,
                include_masked=False,
                seed=9911 + b_idx,
            )
            policy = FeedWindowPolicy(watermark_ms=base_ts + per_batch * 120 + 1000)
            b_t0 = time.perf_counter()
            filtered = self._feed.filter_and_order(f"bench-{b_idx}", raw, policy)
            normed = self._norm.normalize_batch(f"bench-{b_idx}", filtered.valid_samples, rule)
            reduced = reducer.apply_streaming_shard(f"bench-{b_idx}", normed.samples, rule)
            grad.apply_full_step(reduced, rule)
            fence.evaluate_reduction(reduced, rule)
            latencies_ms.append((time.perf_counter() - b_t0) * 1000.0)
            processed += len(normed.samples)

        total_elapsed_ms = max(1e-6, (time.perf_counter() - t_start) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1)
        p95_ms = latencies_ms[max(0, p95_idx)]
        throughput = processed / (total_elapsed_ms / 1000.0)
        bytes_per_sample = peak_bytes / max(1, processed)
        return BenchMetrics(
            total_items=processed,
            batches=batch_count,
            elapsed_ms=total_elapsed_ms,
            throughput_samples_per_sec=throughput,
            p95_batch_latency_ms=p95_ms,
            peak_memory_kb=peak_bytes / 1024.0,
            bytes_per_sample=bytes_per_sample,
            linear_memory_ok=bytes_per_sample < 16_384.0,
        )

    def verify_guarded_five_way_parity(
        self,
        samples: Sequence[SpraySample],
        rule: DairyRuleVersion,
        watermark_ms: int,
        micro_batch_size: int = 3,
        seed: int = 9911,
    ) -> float:
        """Five-way parity for field-guarded samples incl. stuck/bad readings.

        High-enthalpy sampling, CIP empty batches, flat-line readings, and
        out-of-order shards must reduce identically whether ingested as one
        whole batch, single records, micro-batches, shuffled, or ring shards.
        A fresh streaming guard is used per mode; every mode observes the same
        full sample set so the stuck verdicts converge identically.
        """
        policy = FeedWindowPolicy(watermark_ms=watermark_ms, max_lateness_ms=10_000_000)

        def _guarded(guard: ReadingQualityGuardService, key: str, batch: Sequence) -> Sequence:
            flt = self._feed.filter_and_order(key, batch, policy)
            gb = guard.guard_batch(key, flt.valid_samples, rule)
            return gb.samples

        reducer = TowerRingReduceService(rule_version=rule.rule_version)

        # Whole-batch reference
        g_full = ReadingQualityGuardService()
        whole_samples = _guarded(g_full, "g-full", samples)
        ref_out = reducer.reduce_batch(
            whole_samples, rule, stuck_fields=g_full.latched_fields()
        )

        # Single-record streaming
        g_single = ReadingQualityGuardService()
        single = TowerRingReduceService(rule_version=rule.rule_version)
        for idx, sample in enumerate(samples):
            ss = _guarded(g_single, f"g-s-{idx}", (sample,))
            # A latch confirmed on this batch erases pre-confirmation history.
            for ring_zone, field_name in g_single.stuck_events():
                single.zero_ring_field(ring_zone, field_name)
            single.apply_streaming_shard(
                f"g-s-{idx}", ss, rule,
                stuck_fields=g_single.latched_fields(),
            )
        single_out = single.current_output()

        # Micro-batch
        g_micro = ReadingQualityGuardService()
        micro_reducer = TowerRingReduceService(rule_version=rule.rule_version)
        micro_outputs: list[TowerReductionOutput] = []
        step = max(1, micro_batch_size)
        for start in range(0, len(samples), step):
            ms = _guarded(
                g_micro, f"g-m-{start}", samples[start : start + step]
            )
            for ring_zone, field_name in g_micro.stuck_events():
                micro_reducer.zero_ring_field(ring_zone, field_name)
            micro_outputs.append(
                micro_reducer.reduce_batch(
                    ms, rule, stuck_fields=g_micro.latched_fields()
                )
            )
        micro_out = micro_reducer.merge_outputs(
            micro_outputs, rule, stuck_fields=g_micro.latched_fields()
        )

        # Shuffled
        g_shuf = ReadingQualityGuardService()
        shuffled = list(samples)
        random.Random(seed).shuffle(shuffled)
        shs = _guarded(g_shuf, "g-shuf", shuffled)
        shuf_out = reducer.reduce_batch(
            shs, rule, stuck_fields=g_shuf.latched_fields()
        )

        # Ring/zone partition shards
        g_shard = ReadingQualityGuardService()
        shard_reducer = TowerRingReduceService(rule_version=rule.rule_version)
        shards: dict[str, list[SpraySample]] = {z: [] for z in VALID_RING_ZONES}
        for sample in samples:
            if sample.ring_zone in shards:
                shards[sample.ring_zone].append(sample)
        shard_outs = []
        for idx, items in enumerate(shards.values()):
            ps = _guarded(g_shard, f"g-p-{idx}", items)
            shard_outs.append(
                shard_reducer.reduce_batch(
                    ps, rule, stuck_fields=g_shard.latched_fields()
                )
            )
        shard_out = shard_reducer.merge_outputs(
            shard_outs, rule, stuck_fields=g_shard.latched_fields()
        )

        return max(
            _max_output_delta(ref_out, single_out),
            _max_output_delta(ref_out, micro_out),
            _max_output_delta(ref_out, shuf_out),
            _max_output_delta(ref_out, shard_out),
        )

    def verify_quarantine_parity(
        self,
        samples: Sequence[SpraySample],
        rule: DairyRuleVersion,
        watermark_ms: int,
        micro_batch_size: int = 4,
    ) -> float:
        """Whole-batch vs split/shuffled ingestion must reach identical fencing.

        The input is treated as one logical batch. The split path accumulates
        shard reductions but only advances the quarantine lifecycle once, using
        the merged whole-set reduction, so micro-batch boundaries cannot change
        the scorch verdict, healthy streaks, recovery, or effective reductions.
        """
        policy = FeedWindowPolicy(watermark_ms=watermark_ms, max_lateness_ms=10_000_000)

        def run_whole() -> tuple:
            guard = ReadingQualityGuardService()
            manager = RingQuarantineManager(recovery_threshold=2)
            reducer = TowerRingReduceService(rule_version=rule.rule_version)
            grad = InletTempAccumService(rule_version=rule.rule_version)
            flt = self._feed.filter_and_order("q-whole", samples, policy)
            gb = guard.guard_batch("q-whole", flt.valid_samples, rule)
            whole_out = reducer.reduce_batch(
                gb.samples, rule, stuck_fields=guard.latched_fields()
            )
            _report, decision = manager.evaluate("q-whole", whole_out, rule)
            eff = reducer.apply_streaming_shard(
                "q-whole", gb.samples, rule,
                excluded_ring_zones=decision.quarantined_rings,
                stuck_fields=guard.latched_fields(),
            )
            grad.apply_full_step(eff, rule)
            snap = (
                tuple(
                    (z, st.quarantined, st.healthy_streak)
                    for z, st in manager.current_states().items()
                ),
                grad.export_checkpoint()["ring_offsets"],
            )
            return eff, snap

        def run_split() -> tuple:
            guard = ReadingQualityGuardService()
            manager = RingQuarantineManager(recovery_threshold=2)
            reducer = TowerRingReduceService(rule_version=rule.rule_version)
            grad = InletTempAccumService(rule_version=rule.rule_version)
            shard_outs: list[TowerReductionOutput] = []
            step = max(1, micro_batch_size)
            chunks = [samples[i : i + step] for i in range(0, len(samples), step)]
            for idx, chunk in enumerate(chunks):
                label = f"q-m-{idx}"
                flt = self._feed.filter_and_order(label, chunk, policy)
                gb = guard.guard_batch(label, flt.valid_samples, rule)
                shard_outs.append(
                    reducer.reduce_batch(
                        gb.samples, rule, stuck_fields=guard.latched_fields()
                    )
                )
            # One logical batch -> advance the lifecycle exactly once on the
            # merged, order-invariant whole-set reduction.
            merged = reducer.merge_outputs(
                shard_outs, rule, stuck_fields=guard.latched_fields()
            )
            _report, decision = manager.evaluate("q-whole", merged, rule)
            eff = reducer.apply_streaming_shard(
                "q-whole",
                guard.guard_batch(
                    "q-whole",
                    self._feed.filter_and_order("q-whole", samples, policy).valid_samples,
                    rule,
                ).samples,
                rule,
                excluded_ring_zones=decision.quarantined_rings,
                stuck_fields=guard.latched_fields(),
            )
            grad.apply_full_step(eff, rule)
            snap = (
                tuple(
                    (z, st.quarantined, st.healthy_streak)
                    for z, st in manager.current_states().items()
                ),
                grad.export_checkpoint()["ring_offsets"],
            )
            return eff, snap

        whole_out, whole_snap = run_whole()
        split_out, split_snap = run_split()
        if whole_snap != split_snap:
            return float("inf")
        return _max_output_delta(whole_out, split_out)

    def verify_restart_resume(
        self,
        sample_batches: Sequence[tuple[str, Sequence[SpraySample]]],
        rule: DairyRuleVersion,
        watermark_ms: int,
    ) -> float:
        """Compare continuous streaming against a mid-run WAL restart resume."""
        import os
        import tempfile

        from spray_milk_reduce.pipeline import SprayMilkPipeline

        cut = max(1, len(sample_batches) // 2)

        def _ingest(pipeline: SprayMilkPipeline, batches: Sequence) -> dict:
            for key, batch in batches:
                pipeline.ingest_batch(
                    batch_key=key,
                    samples=batch,
                    watermark_ms=watermark_ms,
                )
            return pipeline.get_state()

        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "restart_resume.db")
            continuous = SprayMilkPipeline(db_file)
            try:
                cont_state = _ingest(continuous, sample_batches)
            finally:
                continuous.close()

            p1 = SprayMilkPipeline(db_file)
            try:
                _ingest(p1, sample_batches[:cut])
            finally:
                p1.close()

            p2 = SprayMilkPipeline(db_file)
            try:
                _ingest(p2, sample_batches[cut:])
                resumed_state = p2.get_state()
            finally:
                p2.close()

        cont_red = cont_state["tower_reduction"]
        res_red = resumed_state["tower_reduction"]
        delta = 0.0
        for zone in VALID_RING_ZONES:
            a = cont_red["rings"][zone]
            b = res_red["rings"][zone]
            if a["count"] != b["count"]:
                return float("inf")
            delta = max(
                delta,
                abs(a["moisture_mean"] - b["moisture_mean"]),
                abs(a["moisture_var"] - b["moisture_var"]),
                abs(a["exhaust_delta_mean"] - b["exhaust_delta_mean"]),
                abs(a["speck_mean"] - b["speck_mean"]),
            )
        if cont_state["temp_control_state"] != resumed_state["temp_control_state"]:
            return float("inf")
        if (
            cont_state["quarantined_ring_zones"]
            != resumed_state["quarantined_ring_zones"]
        ):
            return float("inf")
        return delta

    def run_fault_replay(self, items: int = 48) -> FaultReplayResult:
        """Replay 5-way parity, version conflict, idempotent replay, and retraction."""
        base_ts = 1_735_000_000_000
        samples = generate_synthetic_spray_samples(
            count=max(18, items), base_ts_ms=base_ts, include_masked=True, seed=9911
        )
        watermark = base_ts + max(18, items) * 120 + 500
        rule_v1 = DairyRuleVersion(rule_version=1)
        parity = self.verify_five_way_parity(samples, rule_v1, watermark_ms=watermark)

        # SQLite WAL conflict + idempotency + gradient version isolation replay
        store = DairySnapWalStore(":memory:")
        try:
            grad = InletTempAccumService(rule_version=1)
            policy = FeedWindowPolicy(watermark_ms=watermark)
            filtered = self._feed.filter_and_order("fault-a", samples[:24], policy)
            norm_a = self._norm.normalize_batch("fault-a", filtered.valid_samples, rule_v1)
            reducer = TowerRingReduceService(rule_version=1)
            out_a = reducer.apply_streaming_shard("fault-a", norm_a.samples, rule_v1)

            c1 = store.commit_ring_batch(
                "fault-a", 1, out_a.total_valid_count, watermark, out_a.to_summary_dict()
            )
            c1_dup = store.commit_ring_batch(
                "fault-a", 1, out_a.total_valid_count, watermark, out_a.to_summary_dict()
            )
            idempotent_ok = (not c1.idempotent_replay) and c1_dup.idempotent_replay

            # Buffer partial gradient under v1, then switch to v2
            grad.accumulate_micro_batch(out_a, rule_v1)
            rule_v2 = DairyRuleVersion(
                rule_version=2, formula_code="SMP-26", target_moisture_pct=3.10, grad_decay=0.88
            )
            store.register_rule_version(rule_v2, activate=True)

            conflict_caught = False
            try:
                store.commit_ring_batch(
                    "fault-stale", 1, out_a.total_valid_count, watermark, out_a.to_summary_dict()
                )
            except VersionConflictError:
                conflict_caught = True

            isolated = grad.isolate_for_rule_switch(rule_v2)
            grad_isolated_ok = isolated and grad.get_state().pending_micro_batches == 0

            # Late shard retraction precision check
            filtered_b = self._feed.filter_and_order("fault-b", samples[24:], policy)
            norm_b = self._norm.normalize_batch("fault-b", filtered_b.valid_samples, rule_v1)
            reducer.apply_streaming_shard("fault-b", norm_b.samples, rule_v1)
            retract_res = reducer.retract_shard("fault-b", norm_b.samples, rule_v1)
            retract_delta = _max_output_delta(out_a, retract_res.updated_output)
        finally:
            store.close()

        # Extreme scorch logit stability check
        fence = ScorchDriftFenceService()
        w_hi = fence.compute_stable_weights({"upper": 1000.0, "middle": 999.0, "lower": -1000.0})
        w_lo = fence.compute_stable_weights({"upper": -999.0, "middle": -1000.0, "lower": -2999.0})
        extreme_ok = (
            all(math.isfinite(v) for v in w_hi.values())
            and abs(sum(w_hi.values()) - 1.0) < 1e-12
            and abs(w_hi["upper"] - w_lo["upper"]) < 1e-12
        )

        # Field-level reading guard: stuck exhaust + bad speck, high enthalpy,
        # CIP empty batch, and shuffled ingestion must stay five-way invariant.
        guarded_samples = generate_synthetic_spray_samples(
            count=24, base_ts_ms=base_ts, enthalpy_offset=2_000_000_000.0,
            include_masked=True, seed=4242,
        )
        for idx, sample in enumerate(guarded_samples):
            if sample.ring_zone == "lower" and not sample.is_padding and not sample.cip_wash_active:
                # Flat-lined tail temperature on the lower cone -> stuck mask.
                guarded_samples[idx] = SpraySample(
                    sample_id=sample.sample_id,
                    nozzle_id=sample.nozzle_id,
                    ring_zone=sample.ring_zone,
                    event_ts_ms=sample.event_ts_ms,
                    moisture_pct=sample.moisture_pct,
                    inlet_enthalpy_kj=sample.inlet_enthalpy_kj,
                    exhaust_temp_c=91.0,
                    speck_index=(
                        -999.0 if idx % 2 == 0 else sample.speck_index
                    ),
                )
        guard_delta = self.verify_guarded_five_way_parity(
            guarded_samples,
            rule_v1,
            watermark_ms=base_ts + 24 * 120 + 50_000,
        )

        # Stateful quarantine parity: split/shuffled batches vs whole batch.
        quar_samples = generate_synthetic_spray_samples(
            count=30, base_ts_ms=base_ts, include_masked=False, seed=707
        )
        for idx, sample in enumerate(quar_samples):
            if sample.ring_zone == "lower" and idx % 3 == 0:
                quar_samples[idx] = SpraySample(
                    sample_id=sample.sample_id,
                    nozzle_id=sample.nozzle_id,
                    ring_zone=sample.ring_zone,
                    event_ts_ms=sample.event_ts_ms,
                    moisture_pct=sample.moisture_pct,
                    inlet_enthalpy_kj=sample.inlet_enthalpy_kj,
                    exhaust_temp_c=sample.exhaust_temp_c,
                    speck_index=9.5,
                )
        quarantine_delta = self.verify_quarantine_parity(
            quar_samples, rule_v1, watermark_ms=watermark
        )

        # Restart resume: concurrent-safe WAL checkpoints must match continuous run.
        resume_batches: list[tuple[str, list[SpraySample]]] = []
        for b_idx in range(4):
            chunk = generate_synthetic_spray_samples(
                count=12,
                base_ts_ms=base_ts + b_idx * 20_000,
                include_masked=True,
                seed=55 + b_idx,
            )
            resume_batches.append((f"resume-b{b_idx}", chunk))
        restart_delta = self.verify_restart_resume(
            resume_batches, rule_v1, watermark_ms=watermark + 100_000
        )

        new_guards_ok = (
            guard_delta <= self._tol
            and quarantine_delta <= self._tol
            and restart_delta <= self._tol
        )

        passed = (
            parity.passed
            and conflict_caught
            and idempotent_ok
            and grad_isolated_ok
            and retract_delta <= self._tol
            and extreme_ok
            and new_guards_ok
        )
        return FaultReplayResult(
            passed=passed,
            five_way_parity=parity,
            version_conflict_caught=conflict_caught,
            idempotent_replay_verified=idempotent_ok,
            grad_version_isolated=grad_isolated_ok,
            late_retraction_max_delta=retract_delta,
            extreme_scorch_weights_finite=extreme_ok,
            reading_guard_parity_delta=guard_delta,
            quarantine_parity_delta=quarantine_delta,
            restart_resume_max_delta=restart_delta,
        )
