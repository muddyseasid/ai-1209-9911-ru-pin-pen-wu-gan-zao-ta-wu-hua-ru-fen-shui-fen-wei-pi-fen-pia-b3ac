"""Contracts for per-field reading-quality guarding and stuck-reading detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Guarded sensor fields. Moisture is the primary measurement and therefore has
# no stuck-detection mask; only exhaust (tail) temperature and speck index are
# field-maskable once they become unreliable (sentinel/non-finite/flat-line).
GUARDED_FIELDS: tuple[str, ...] = ("exhaust", "speck")


@dataclass(frozen=True, slots=True)
class FieldReadingState:
    """Per-ring, per-field quality counters for one guarded batch."""

    field_name: str
    ring_zone: str
    observed_count: int
    valid_count: int
    bad_reading_count: int
    stuck_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_name": self.field_name,
            "ring_zone": self.ring_zone,
            "observed_count": self.observed_count,
            "valid_count": self.valid_count,
            "bad_reading_count": self.bad_reading_count,
            "stuck_detected": self.stuck_detected,
        }


@dataclass(frozen=True, slots=True)
class ReadingQualityReport:
    """Batch-level reading-quality audit for every ring and guarded field."""

    batch_key: str
    rule_version: int
    field_states: dict[str, dict[str, FieldReadingState]] = field(default_factory=dict)
    bad_reading_total: int = 0
    stuck_ring_field_total: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "rule_version": self.rule_version,
            "bad_reading_total": self.bad_reading_total,
            "stuck_ring_field_total": self.stuck_ring_field_total,
            "field_states": {
                field_name: {zone: st.to_dict() for zone, st in by_zone.items()}
                for field_name, by_zone in self.field_states.items()
            },
        }


@dataclass(frozen=True, slots=True)
class GuardedPowderSample:
    """Normalized sample annotated with per-field eligibility flags.

    A field flagged ``False`` contributes strictly zero to its ring's
    sufficient statistics, so a distorted tail temperature or a flat-lined
    speck sensor can never leak into moisture summaries or temperature control
    while the sample's trustworthy moisture/enthalpy readings are retained.
    """

    sample_id: str
    nozzle_id: str
    ring_zone: str
    event_ts_ms: int
    rule_version: int
    moisture_pct: float
    inlet_enthalpy_kj: float
    norm_moisture: float
    norm_enthalpy: float
    exhaust_delta_norm: float
    speck_index: float
    exhaust_valid: bool
    speck_valid: bool

    def canonical_key(self) -> tuple[str, int, str, str]:
        return (self.ring_zone, self.event_ts_ms, self.nozzle_id, self.sample_id)


@dataclass(frozen=True, slots=True)
class GuardedNormalizedBatch:
    """Guarded samples plus the reading-quality audit for one batch."""

    batch_key: str
    rule_version: int
    samples: tuple[GuardedPowderSample, ...]
    quality_report: ReadingQualityReport
