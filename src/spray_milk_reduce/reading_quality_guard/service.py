"""Field-level reading-quality guard: sentinel/non-finite and stuck-reading masks."""

from __future__ import annotations

import math
from typing import Any, Sequence

from spray_milk_reduce.atomizer_run_feed.contracts import (
    VALID_RING_ZONES,
    SpraySample,
)
from spray_milk_reduce.dairy_snap_wal.contracts import DairyRuleVersion
from spray_milk_reduce.powder_humid_norm.service import PowderHumidNormService

from .contracts import (
    GUARDED_FIELDS,
    FieldReadingState,
    GuardedNormalizedBatch,
    GuardedPowderSample,
    ReadingQualityReport,
)


class _FieldTracker:
    """Streaming per-ring/field tracker for sentinel and stuck detection.

    Stuck (flat-line) detection is maintained incrementally over the whole
    ingestion stream rather than per batch, so single-record, micro-batch,
    whole-batch, shuffled, and sharded ingestion all observe exactly the same
    field-validity flags for any given sample. Only bounded constant-size state
    is retained per ring/field.

    A flat-line is latched: once at least two good readings are identical the
    sensor is treated as faulty until the calibration rule version changes
    (automatic un-sticking would require retaining full reading history and
    could not be made order-independent). The latch makes every ingestion mode
    converge to identical accumulators once pre-confirmation contributions are
    zeroed by the downstream reducer.
    """

    __slots__ = ("observed", "bad", "first_good", "distinct_good", "latched_stuck", "newly_stuck")

    def __init__(self) -> None:
        self.observed = 0
        self.bad = 0
        self.first_good: float | None = None
        self.distinct_good = 0
        self.latched_stuck = False
        self.newly_stuck = False

    def observe(self, value: float) -> bool:
        """Record one raw reading and return its immediate finite/sentinel flag."""
        self.observed += 1
        if math.isnan(value) or math.isinf(value) or value <= -900.0:
            self.bad += 1
            return False
        if self.first_good is None:
            self.first_good = value
            self.distinct_good = 1
        elif value != self.first_good:
            self.distinct_good += 1
        if not self.latched_stuck and self.distinct_good == 1 and (self.observed - self.bad) >= 2:
            self.latched_stuck = True
            self.newly_stuck = True
        return True

    @property
    def stuck(self) -> bool:
        return self.latched_stuck

    @property
    def valid_count(self) -> int:
        good = self.observed - self.bad
        return 0 if self.latched_stuck else good

    def checkpoint(self) -> dict[str, Any]:
        return {
            "observed": self.observed,
            "bad": self.bad,
            "first_good": self.first_good,
            "distinct_good": self.distinct_good,
            "latched_stuck": self.latched_stuck,
        }

    def load(self, payload: dict[str, Any]) -> None:
        self.observed = int(payload["observed"])
        self.bad = int(payload["bad"])
        self.first_good = payload["first_good"]
        self.distinct_good = int(payload["distinct_good"])
        self.latched_stuck = bool(payload.get("latched_stuck", False))
        self.newly_stuck = False


class ReadingQualityGuardService:
    """Annotates normalized samples with per-field validity flags.

    Whole-sample masks (padding / CIP wash / causal fence / invalid zone /
    moisture-or-enthalpy sentinel) remain handled upstream in
    ``atomizer_run_feed``. This stage additionally isolates *field-level*
    failures without discarding trustworthy co-readings:

    * non-finite or sentinel exhaust (tail) temperature / speck values;
    * stuck sensors: every good field reading within a ring is identical
      (flat-line), which makes the signal non-informative and must not feed
      temperature control or scorch weighting.

    The stuck tracker is streaming and order-invariant, so the verdict for a
    sample depends only on the full set of ingested readings and never on how
    the samples are cut into batches.
    """

    def __init__(
        self,
        norm_service: PowderHumidNormService | None = None,
        sentinel_floor: float = -900.0,
    ) -> None:
        self._norm = norm_service or PowderHumidNormService()
        self._sentinel_floor = sentinel_floor
        self._last_stuck_events: tuple[tuple[str, str], ...] = ()
        self._trackers: dict[str, dict[str, _FieldTracker]] = {
            field_name: {z: _FieldTracker() for z in VALID_RING_ZONES}
            for field_name in GUARDED_FIELDS
        }

    @property
    def norm_service(self) -> PowderHumidNormService:
        return self._norm

    def stuck_events(self) -> tuple[tuple[str, str], ...]:
        """Return ``(field_name, ring_zone)`` pairs newly latched as stuck."""
        return self._last_stuck_events

    def latched_fields(self) -> tuple[tuple[str, str], ...]:
        """Return every ``(ring_zone, field_name)`` pair currently latched."""
        return tuple(
            (zone, field_name)
            for field_name in GUARDED_FIELDS
            for zone in VALID_RING_ZONES
            if self._trackers[field_name][zone].latched_stuck
        )

    def reset(self) -> None:
        """Clear all streaming field trackers (e.g. on rule version switch)."""
        self._last_stuck_events = ()
        self._trackers = {
            field_name: {z: _FieldTracker() for z in VALID_RING_ZONES}
            for field_name in GUARDED_FIELDS
        }

    def _field_value(self, field_name: str, sample: SpraySample) -> float:
        return (
            sample.exhaust_temp_c if field_name == "exhaust" else sample.speck_index
        )

    def guard_batch(
        self,
        batch_key: str,
        samples: Sequence[SpraySample],
        rule: DairyRuleVersion,
        mutate: bool = True,
    ) -> GuardedNormalizedBatch:
        """Normalize a pre-filtered batch and attach per-field quality flags.

        When ``mutate`` is False (e.g. retracting a historical batch) the
        streaming trackers are not advanced; flags reflect the current latch
        state plus per-sample finite/sentinel checks only.
        """
        normed_batch = self._norm.normalize_batch(batch_key, samples, rule)

        ordered = sorted(samples, key=lambda item: item.canonical_key())
        # Immediate per-sample finite/sentinel flags, keyed by sample id.
        immediate_flags: dict[str, dict[str, bool]] = {
            field_name: {} for field_name in GUARDED_FIELDS
        }
        for sample in ordered:
            for field_name in GUARDED_FIELDS:
                tracker = self._trackers[field_name][sample.ring_zone]
                if mutate:
                    immediate_flags[field_name][sample.sample_id] = tracker.observe(
                        self._field_value(field_name, sample)
                    )
                else:
                    value = self._field_value(field_name, sample)
                    immediate_flags[field_name][sample.sample_id] = not (
                        math.isnan(value) or math.isinf(value) or value <= -900.0
                    )

        field_states: dict[str, dict[str, FieldReadingState]] = {}
        bad_total = 0
        stuck_total = 0
        stuck_events: list[tuple[str, str]] = []
        for field_name in GUARDED_FIELDS:
            field_states[field_name] = {}
            for zone in VALID_RING_ZONES:
                tracker = self._trackers[field_name][zone]
                if mutate and tracker.newly_stuck:
                    stuck_events.append((zone, field_name))
                if mutate:
                    tracker.newly_stuck = False
                if tracker.observed == 0:
                    field_states[field_name][zone] = FieldReadingState(
                        field_name=field_name,
                        ring_zone=zone,
                        observed_count=0,
                        valid_count=0,
                        bad_reading_count=0,
                        stuck_detected=False,
                    )
                    continue
                if tracker.stuck:
                    stuck_total += 1
                state = FieldReadingState(
                    field_name=field_name,
                    ring_zone=zone,
                    observed_count=tracker.observed,
                    valid_count=tracker.valid_count,
                    bad_reading_count=tracker.bad,
                    stuck_detected=tracker.stuck,
                )
                field_states[field_name][zone] = state
                bad_total += tracker.bad
        self._last_stuck_events = tuple(stuck_events) if mutate else ()

        guarded: list[GuardedPowderSample] = []
        for item in normed_batch.samples:
            exhaust_ok = immediate_flags["exhaust"][item.sample_id]
            speck_ok = immediate_flags["speck"][item.sample_id]
            if self._trackers["exhaust"][item.ring_zone].stuck:
                exhaust_ok = False
            if self._trackers["speck"][item.ring_zone].stuck:
                speck_ok = False
            guarded.append(
                GuardedPowderSample(
                    sample_id=item.sample_id,
                    nozzle_id=item.nozzle_id,
                    ring_zone=item.ring_zone,
                    event_ts_ms=item.event_ts_ms,
                    rule_version=item.rule_version,
                    moisture_pct=item.moisture_pct,
                    inlet_enthalpy_kj=item.inlet_enthalpy_kj,
                    norm_moisture=item.norm_moisture,
                    norm_enthalpy=item.norm_enthalpy,
                    exhaust_delta_norm=item.exhaust_delta_norm,
                    speck_index=item.speck_index,
                    exhaust_valid=exhaust_ok,
                    speck_valid=speck_ok,
                )
            )
        report = ReadingQualityReport(
            batch_key=batch_key,
            rule_version=rule.rule_version,
            field_states=field_states,
            bad_reading_total=bad_total,
            stuck_ring_field_total=stuck_total,
        )
        return GuardedNormalizedBatch(
            batch_key=batch_key,
            rule_version=rule.rule_version,
            samples=tuple(guarded),
            quality_report=report,
        )

    def export_checkpoint(self) -> dict[str, Any]:
        """Serialize streaming field trackers for WAL persistence."""
        return {
            field_name: {
                zone: tracker.checkpoint()
                for zone, tracker in by_zone.items()
            }
            for field_name, by_zone in self._trackers.items()
        }

    def load_checkpoint(self, payload: dict[str, Any]) -> None:
        """Rebuild streaming field trackers from a WAL checkpoint."""
        self._trackers = {
            field_name: {z: _FieldTracker() for z in VALID_RING_ZONES}
            for field_name in GUARDED_FIELDS
        }
        for field_name, by_zone in payload.items():
            for zone, raw in by_zone.items():
                self._trackers[field_name][zone].load(raw)
