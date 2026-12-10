"""Stateful per-ring quarantine manager with hysteresis-based recovery.

Recovery is never decided by a single improved batch (which would risk an
immediate relapse) nor delayed indefinitely (which would miss moisture
corrections). A ring is released only after ``recovery_threshold`` consecutive
batches where the stateless fence no longer flags it; the manager is therefore
the single component that decides whether and when a ring rejoins aggregation.
"""

from __future__ import annotations

from typing import Any

from spray_milk_reduce.dairy_snap_wal.contracts import DairyRuleVersion
from spray_milk_reduce.tower_ring_reduce.contracts import TowerReductionOutput

from .contracts import DriftFenceReport, RingQuarantineAction
from .quarantine_contracts import QuarantineDecision, RingQuarantineState
from .service import ScorchDriftFenceService

_RINGS: tuple[str, ...] = ("upper", "middle", "lower")


class RingQuarantineManager:
    """State machine wrapping the stateless :class:`ScorchDriftFenceService`."""

    def __init__(
        self,
        fence: ScorchDriftFenceService | None = None,
        recovery_threshold: int = 3,
    ) -> None:
        if recovery_threshold < 1:
            raise ValueError("recovery_threshold must be >= 1")
        self._fence = fence or ScorchDriftFenceService()
        self._recovery_threshold = recovery_threshold
        self._rule_version = 1
        self._last_batch_key: str | None = None
        self._prev_states: dict[str, RingQuarantineState] | None = None
        self._states: dict[str, RingQuarantineState] = {
            z: RingQuarantineState(
                ring_zone=z,
                quarantined=False,
                reason="",
                healthy_streak=0,
                quarantined_since_batch=None,
                recovered_at_batch=None,
                rule_version=1,
            )
            for z in _RINGS
        }

    @property
    def fence(self) -> ScorchDriftFenceService:
        return self._fence

    @property
    def recovery_threshold(self) -> int:
        return self._recovery_threshold

    def quarantined_rings(self) -> tuple[str, ...]:
        return tuple(z for z in _RINGS if self._states[z].quarantined)

    def reset_for_rule(self, rule: DairyRuleVersion) -> None:
        """Quarantine lifecycle is version-scoped; rule switches reset it."""
        self._rule_version = rule.rule_version
        self._last_batch_key = None
        self._prev_states = None
        self._states = {
            z: RingQuarantineState(
                ring_zone=z,
                quarantined=False,
                reason="",
                healthy_streak=0,
                quarantined_since_batch=None,
                recovered_at_batch=None,
                rule_version=rule.rule_version,
            )
            for z in _RINGS
        }

    def peek(
        self,
        full_reduction: TowerReductionOutput,
        rule: DairyRuleVersion,
    ) -> DriftFenceReport:
        """Compute the stateless fence report without advancing lifecycle state."""
        if rule.rule_version != self._rule_version:
            self.reset_for_rule(rule)
        return self._fence.evaluate_reduction(full_reduction, rule)

    def evaluate(
        self,
        batch_key: str,
        full_reduction: TowerReductionOutput,
        rule: DairyRuleVersion,
    ) -> tuple[DriftFenceReport, QuarantineDecision]:
        """Evaluate scorch drift and advance the quarantine lifecycle state."""
        if rule.rule_version != self._rule_version:
            self.reset_for_rule(rule)
        report = self._fence.evaluate_reduction(full_reduction, rule)
        decision = self._advance(batch_key, report, rule.rule_version)
        return report, decision

    def _advance(
        self, batch_key: str, report: DriftFenceReport, rule_version: int
    ) -> QuarantineDecision:
        flagged = {a.ring_zone: a for a in report.quarantined_actions}
        # Snapshot current states so a same-batch re-evaluation can roll back.
        self._prev_states = dict(self._states)
        self._last_batch_key = batch_key

        newly: list[RingQuarantineAction] = []
        recovered: list[RingQuarantineState] = []
        next_states: dict[str, RingQuarantineState] = {}
        for z in _RINGS:
            current = self._states[z]
            if z in flagged:
                action = flagged[z]
                if not current.quarantined:
                    newly.append(action)
                next_states[z] = RingQuarantineState(
                    ring_zone=z,
                    quarantined=True,
                    reason=action.reason,
                    healthy_streak=0,
                    quarantined_since_batch=(
                        current.quarantined_since_batch or batch_key
                    ),
                    recovered_at_batch=None,
                    rule_version=rule_version,
                )
                continue

            if not current.quarantined:
                next_states[z] = RingQuarantineState(
                    ring_zone=z,
                    quarantined=False,
                    reason="",
                    healthy_streak=0,
                    quarantined_since_batch=None,
                    recovered_at_batch=current.recovered_at_batch,
                    rule_version=rule_version,
                )
                continue

            streak = current.healthy_streak + 1
            if streak >= self._recovery_threshold:
                restored = RingQuarantineState(
                    ring_zone=z,
                    quarantined=False,
                    reason="",
                    healthy_streak=0,
                    quarantined_since_batch=None,
                    recovered_at_batch=batch_key,
                    rule_version=rule_version,
                )
                recovered.append(restored)
                next_states[z] = restored
            else:
                # Keep the ring isolated while it accrues consecutive healthy
                # batches: an early release would risk scorch relapse.
                next_states[z] = RingQuarantineState(
                    ring_zone=z,
                    quarantined=True,
                    reason=current.reason,
                    healthy_streak=streak,
                    quarantined_since_batch=current.quarantined_since_batch,
                    recovered_at_batch=None,
                    rule_version=rule_version,
                )

        self._states = next_states
        decision = QuarantineDecision(
            batch_key=batch_key,
            rule_version=rule_version,
            ring_states=dict(next_states),
            newly_quarantined=tuple(newly),
            recovered=tuple(recovered),
            quarantined_rings=tuple(
                z for z, st in next_states.items() if st.quarantined
            ),
            recovery_threshold=self._recovery_threshold,
        )
        return decision

    def snapshot(self) -> dict[str, Any]:
        """Serialize the lifecycle state for WAL checkpointing."""
        return {
            "rule_version": self._rule_version,
            "recovery_threshold": self._recovery_threshold,
            "ring_states": {z: st.to_dict() for z, st in self._states.items()},
        }

    def load_snapshot(self, payload: dict[str, Any]) -> None:
        """Rebuild the lifecycle state from a WAL checkpoint."""
        self._rule_version = int(payload["rule_version"])
        self._recovery_threshold = int(
            payload.get("recovery_threshold", self._recovery_threshold)
        )
        states: dict[str, RingQuarantineState] = {}
        for z in _RINGS:
            raw = payload["ring_states"][z]
            states[z] = RingQuarantineState(
                ring_zone=z,
                quarantined=bool(raw["quarantined"]),
                reason=str(raw.get("reason", "")),
                healthy_streak=int(raw.get("healthy_streak", 0)),
                quarantined_since_batch=raw.get("quarantined_since_batch"),
                recovered_at_batch=raw.get("recovered_at_batch"),
                rule_version=int(raw.get("rule_version", self._rule_version)),
            )
        self._states = states

    def current_states(self) -> dict[str, RingQuarantineState]:
        return dict(self._states)
