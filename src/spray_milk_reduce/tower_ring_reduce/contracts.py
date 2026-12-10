"""Contracts for canonical binary-tree tower ring reduction and retraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

DoubleDouble = tuple[float, float]


class ReducibleSample(Protocol):
    """Structural type shared by plain and field-guarded normalized samples."""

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

    def canonical_key(self) -> tuple[str, int, str, str]: ...


@dataclass(frozen=True, slots=True)
class RingAccumulatorState:
    """Constant-size double-double sufficient statistics for one tower ring."""

    ring_zone: str
    rule_version: int
    count: int
    moisture_mean_dd: DoubleDouble
    moisture_ssq_dd: DoubleDouble
    norm_moisture_mean_dd: DoubleDouble
    norm_moisture_ssq_dd: DoubleDouble
    enthalpy_mean_dd: DoubleDouble
    exhaust_delta_sum_dd: DoubleDouble
    speck_sum_dd: DoubleDouble
    exhaust_valid_count: int = 0
    speck_valid_count: int = 0

    def to_summary(self) -> "RingReductionSummary":
        """Project exact double-double state to rounded float summary."""
        if self.count <= 0:
            return RingReductionSummary(
                ring_zone=self.ring_zone,
                rule_version=self.rule_version,
                count=0,
                moisture_mean=0.0,
                moisture_var=0.0,
                norm_moisture_mean=0.0,
                norm_moisture_var=0.0,
                enthalpy_mean=0.0,
                exhaust_delta_mean=0.0,
                speck_mean=0.0,
                exhaust_valid_count=0,
                speck_valid_count=0,
            )
        m_mean = self.moisture_mean_dd[0] + self.moisture_mean_dd[1]
        m_var = max(0.0, (self.moisture_ssq_dd[0] + self.moisture_ssq_dd[1]) / self.count)
        nm_mean = self.norm_moisture_mean_dd[0] + self.norm_moisture_mean_dd[1]
        nm_var = max(
            0.0,
            (self.norm_moisture_ssq_dd[0] + self.norm_moisture_ssq_dd[1]) / self.count,
        )
        e_mean = self.enthalpy_mean_dd[0] + self.enthalpy_mean_dd[1]
        ex_mean = (
            (self.exhaust_delta_sum_dd[0] + self.exhaust_delta_sum_dd[1])
            / self.exhaust_valid_count
            if self.exhaust_valid_count > 0
            else 0.0
        )
        sp_mean = (
            (self.speck_sum_dd[0] + self.speck_sum_dd[1]) / self.speck_valid_count
            if self.speck_valid_count > 0
            else 0.0
        )
        return RingReductionSummary(
            ring_zone=self.ring_zone,
            rule_version=self.rule_version,
            count=self.count,
            moisture_mean=m_mean,
            moisture_var=m_var,
            norm_moisture_mean=nm_mean,
            norm_moisture_var=nm_var,
            enthalpy_mean=e_mean,
            exhaust_delta_mean=ex_mean,
            speck_mean=sp_mean,
            exhaust_valid_count=self.exhaust_valid_count,
            speck_valid_count=self.speck_valid_count,
        )


@dataclass(frozen=True, slots=True)
class RingReductionSummary:
    """Float-projected reduction statistics for one tower ring."""

    ring_zone: str
    rule_version: int
    count: int
    moisture_mean: float
    moisture_var: float
    norm_moisture_mean: float
    norm_moisture_var: float
    enthalpy_mean: float
    exhaust_delta_mean: float
    speck_mean: float
    exhaust_valid_count: int = 0
    speck_valid_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ring_zone": self.ring_zone,
            "rule_version": self.rule_version,
            "count": self.count,
            "moisture_mean": round(self.moisture_mean, 12),
            "moisture_var": round(self.moisture_var, 12),
            "norm_moisture_mean": round(self.norm_moisture_mean, 12),
            "norm_moisture_var": round(self.norm_moisture_var, 12),
            "enthalpy_mean": round(self.enthalpy_mean, 6),
            "exhaust_delta_mean": round(self.exhaust_delta_mean, 12),
            "speck_mean": round(self.speck_mean, 12),
            "exhaust_valid_count": self.exhaust_valid_count,
            "speck_valid_count": self.speck_valid_count,
        }


@dataclass(frozen=True, slots=True)
class TowerReductionOutput:
    """Complete reduction snapshot across upper, middle, and lower rings."""

    rule_version: int
    total_valid_count: int
    ring_states: dict[str, RingAccumulatorState]
    ring_summaries: dict[str, RingReductionSummary]
    pack_strategy: str = "canonical_ring"
    excluded_ring_zones: tuple[str, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "total_valid_count": self.total_valid_count,
            "excluded_ring_zones": list(self.excluded_ring_zones),
            "rings": {z: s.to_dict() for z, s in self.ring_summaries.items()},
        }


@dataclass(frozen=True, slots=True)
class RetractionResult:
    """Outcome of subtracting a retracted late shard from tower ring state."""

    retracted_batch_key: str
    rule_version: int
    retracted_count: int
    updated_output: TowerReductionOutput
