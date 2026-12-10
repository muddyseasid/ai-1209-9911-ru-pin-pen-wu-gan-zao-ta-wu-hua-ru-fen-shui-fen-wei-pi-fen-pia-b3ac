"""Contracts for stateful ring quarantine with hysteresis-based recovery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .contracts import RingQuarantineAction


@dataclass(frozen=True, slots=True)
class RingQuarantineState:
    """Per-ring lifecycle state machine tracking isolation and recovery."""

    ring_zone: str
    quarantined: bool
    reason: str
    healthy_streak: int
    quarantined_since_batch: str | None
    recovered_at_batch: str | None
    rule_version: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ring_zone": self.ring_zone,
            "quarantined": self.quarantined,
            "reason": self.reason,
            "healthy_streak": self.healthy_streak,
            "quarantined_since_batch": self.quarantined_since_batch,
            "recovered_at_batch": self.recovered_at_batch,
            "rule_version": self.rule_version,
        }


@dataclass(frozen=True, slots=True)
class QuarantineDecision:
    """Disposition returned by the stateful fence for one evaluated batch."""

    batch_key: str
    rule_version: int
    ring_states: dict[str, RingQuarantineState]
    newly_quarantined: tuple[RingQuarantineAction, ...]
    recovered: tuple[RingQuarantineState, ...]
    quarantined_rings: tuple[str, ...]
    recovery_threshold: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "rule_version": self.rule_version,
            "recovery_threshold": self.recovery_threshold,
            "quarantined_rings": list(self.quarantined_rings),
            "newly_quarantined": [a.to_dict() for a in self.newly_quarantined],
            "recovered": [s.to_dict() for s in self.recovered],
            "ring_states": {z: s.to_dict() for z, s in self.ring_states.items()},
        }
