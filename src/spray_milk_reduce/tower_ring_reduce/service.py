"""Canonical-key binary-tree reduction with error-free double-double arithmetic."""

from __future__ import annotations

from collections import deque
from typing import Any, Sequence

from spray_milk_reduce.dairy_snap_wal.contracts import DairyRuleVersion

from .contracts import (
    DoubleDouble,
    ReducibleSample,
    RetractionResult,
    RingAccumulatorState,
    TowerReductionOutput,
)

_RING_ZONES: tuple[str, ...] = ("upper", "middle", "lower")
_SPLIT: float = 134217729.0  # 2**27 + 1 for exact Dekker product split
_ZERO_DD: DoubleDouble = (0.0, 0.0)


def _two_sum(a: float, b: float) -> DoubleDouble:
    s = a + b
    v = s - a
    return (s, (a - (s - v)) + (b - v))


def _two_prod(a: float, b: float) -> DoubleDouble:
    p = a * b
    ca = _SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    return (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)


def _dd_add(a: DoubleDouble, b: DoubleDouble) -> DoubleDouble:
    sh, sl = _two_sum(a[0], b[0])
    th, tl = _two_sum(a[1], b[1])
    sh, e1 = _two_sum(sh, sl + th)
    return _two_sum(sh, e1 + tl)


def _dd_sub(a: DoubleDouble, b: DoubleDouble) -> DoubleDouble:
    return _dd_add(a, (-b[0], -b[1]))


def _dd_mul(a: DoubleDouble, b: DoubleDouble) -> DoubleDouble:
    ph, pl = _two_prod(a[0], b[0])
    return _two_sum(ph, pl + a[0] * b[1] + a[1] * b[0])


def _dd_mul_int(a: DoubleDouble, k: int) -> DoubleDouble:
    return _dd_mul(a, (float(k), 0.0))


def _dd_div_int(a: DoubleDouble, k: int) -> DoubleDouble:
    kf = float(k)
    q1 = a[0] / kf
    rem = _dd_sub(a, _two_prod(q1, kf))
    return _two_sum(q1, (rem[0] + rem[1]) / kf)


def _empty_ring_state(ring_zone: str, rule_version: int) -> RingAccumulatorState:
    return RingAccumulatorState(
        ring_zone, rule_version, 0,
        _ZERO_DD, _ZERO_DD, _ZERO_DD, _ZERO_DD, _ZERO_DD, _ZERO_DD, _ZERO_DD,
    )


def _sample_field_valid(sample: ReducibleSample, field_name: str) -> bool:
    """Plain normalized samples have all fields valid; guarded samples carry flags."""
    flag = getattr(sample, f"{field_name}_valid", None)
    return True if flag is None else bool(flag)


def _ring_field_masked(
    stuck_fields: frozenset[tuple[str, str]], ring_zone: str, field_name: str
) -> bool:
    return (ring_zone, field_name) in stuck_fields


def _leaf_state(
    sample: ReducibleSample,
    stuck_fields: frozenset[tuple[str, str]] = frozenset(),
) -> RingAccumulatorState:
    exhaust_ok = _sample_field_valid(sample, "exhaust") and not _ring_field_masked(
        stuck_fields, sample.ring_zone, "exhaust"
    )
    speck_ok = _sample_field_valid(sample, "speck") and not _ring_field_masked(
        stuck_fields, sample.ring_zone, "speck"
    )
    return RingAccumulatorState(
        sample.ring_zone, sample.rule_version, 1,
        (sample.moisture_pct, 0.0), _ZERO_DD,
        (sample.norm_moisture, 0.0), _ZERO_DD,
        (sample.inlet_enthalpy_kj, 0.0),
        (sample.exhaust_delta_norm, 0.0) if exhaust_ok else _ZERO_DD,
        (sample.speck_index, 0.0) if speck_ok else _ZERO_DD,
        1 if exhaust_ok else 0,
        1 if speck_ok else 0,
    )


def _merge_mean_ssq(
    n_a: int, mean_a: DoubleDouble, ssq_a: DoubleDouble,
    n_b: int, mean_b: DoubleDouble, ssq_b: DoubleDouble,
) -> tuple[DoubleDouble, DoubleDouble]:
    n_tot = n_a + n_b
    delta = _dd_sub(mean_b, mean_a)
    delta_per_n = _dd_div_int(delta, n_tot)
    mean_new = _dd_add(mean_a, _dd_mul_int(delta_per_n, n_b))
    cross = _dd_mul_int(_dd_mul(delta, delta_per_n), n_a * n_b)
    return mean_new, _dd_add(_dd_add(ssq_a, ssq_b), cross)


def _retract_mean_ssq(
    n_tot: int, mean_tot: DoubleDouble, ssq_tot: DoubleDouble,
    n_rem: int, mean_rem: DoubleDouble, ssq_rem: DoubleDouble,
) -> tuple[DoubleDouble, DoubleDouble]:
    n_new = n_tot - n_rem
    if n_new <= 0:
        return _ZERO_DD, _ZERO_DD
    mean_new = _dd_div_int(
        _dd_sub(_dd_mul_int(mean_tot, n_tot), _dd_mul_int(mean_rem, n_rem)), n_new
    )
    delta = _dd_sub(mean_rem, mean_new)
    cross = _dd_mul_int(_dd_mul(delta, _dd_div_int(delta, n_tot)), n_rem * n_new)
    ssq_new = _dd_sub(_dd_sub(ssq_tot, ssq_rem), cross)
    return mean_new, (_ZERO_DD if ssq_new[0] + ssq_new[1] < 0.0 else ssq_new)


class TowerRingReduceService:
    """Order- and partition-invariant canonical binary-tree reducer for tower rings."""

    def __init__(self, rule_version: int = 1, max_history_entries: int = 32) -> None:
        self._rule_version = rule_version
        self._ring_states = {z: _empty_ring_state(z, rule_version) for z in _RING_ZONES}
        # Unfenced cumulative state retains every ring, including quarantined
        # ones, so scorch/recovery evaluation always sees the whole stream.
        self._global_states = {
            z: _empty_ring_state(z, rule_version) for z in _RING_ZONES
        }
        self._recent_shard_states: deque[tuple[str, dict[str, RingAccumulatorState]]] = deque(
            maxlen=max(1, max_history_entries)
        )

    @property
    def rule_version(self) -> int:
        return self._rule_version

    def reset_for_rule(self, rule: DairyRuleVersion) -> None:
        """Reset streaming ring accumulators when rule version switches."""
        self._rule_version = rule.rule_version
        self._ring_states = {z: _empty_ring_state(z, rule.rule_version) for z in _RING_ZONES}
        self._global_states = {
            z: _empty_ring_state(z, rule.rule_version) for z in _RING_ZONES
        }
        self._recent_shard_states.clear()

    def merge_ring_states(
        self, a: RingAccumulatorState, b: RingAccumulatorState
    ) -> RingAccumulatorState:
        """Associative exact merge of two double-double ring accumulator states."""
        if a.ring_zone != b.ring_zone:
            raise ValueError(f"Cannot merge distinct rings: {a.ring_zone} vs {b.ring_zone}")
        if a.rule_version != b.rule_version:
            raise ValueError(
                f"Cannot merge mismatched rule versions: {a.rule_version} vs {b.rule_version}"
            )
        if a.count == 0:
            return b
        if b.count == 0:
            return a
        m_mean, m_ssq = _merge_mean_ssq(
            a.count, a.moisture_mean_dd, a.moisture_ssq_dd,
            b.count, b.moisture_mean_dd, b.moisture_ssq_dd,
        )
        nm_mean, nm_ssq = _merge_mean_ssq(
            a.count, a.norm_moisture_mean_dd, a.norm_moisture_ssq_dd,
            b.count, b.norm_moisture_mean_dd, b.norm_moisture_ssq_dd,
        )
        e_mean, _ = _merge_mean_ssq(
            a.count, a.enthalpy_mean_dd, _ZERO_DD, b.count, b.enthalpy_mean_dd, _ZERO_DD
        )
        return RingAccumulatorState(
            a.ring_zone, a.rule_version, a.count + b.count,
            m_mean, m_ssq, nm_mean, nm_ssq, e_mean,
            _dd_add(a.exhaust_delta_sum_dd, b.exhaust_delta_sum_dd),
            _dd_add(a.speck_sum_dd, b.speck_sum_dd),
            a.exhaust_valid_count + b.exhaust_valid_count,
            a.speck_valid_count + b.speck_valid_count,
        )

    def _binary_tree_fold(
        self,
        ring_zone: str,
        rule_version: int,
        samples: Sequence[ReducibleSample],
        stuck_fields: frozenset[tuple[str, str]] = frozenset(),
    ) -> RingAccumulatorState:
        """Sort by canonical key and fold via deterministic pairwise binary tree."""
        if not samples:
            return _empty_ring_state(ring_zone, rule_version)
        level = [
            _leaf_state(s, stuck_fields)
            for s in sorted(samples, key=lambda x: x.canonical_key())
        ]
        while len(level) > 1:
            next_level: list[RingAccumulatorState] = []
            for idx in range(0, len(level), 2):
                if idx + 1 < len(level):
                    next_level.append(self.merge_ring_states(level[idx], level[idx + 1]))
                else:
                    next_level.append(level[idx])
            level = next_level
        return level[0]

    def reduce_batch(
        self,
        samples: Sequence[ReducibleSample],
        rule: DairyRuleVersion,
        excluded_ring_zones: Sequence[str] = (),
        stuck_fields: Sequence[tuple[str, str]] = (),
    ) -> TowerReductionOutput:
        """Statelessly reduce a batch across upper, middle, and lower tower rings."""
        excluded = frozenset(excluded_ring_zones)
        stuck = frozenset(stuck_fields)
        grouped: dict[str, list[ReducibleSample]] = {z: [] for z in _RING_ZONES}
        for s in samples:
            if s.ring_zone in grouped and s.ring_zone not in excluded:
                grouped[s.ring_zone].append(s)
        states = {
            z: self._binary_tree_fold(z, rule.rule_version, grouped[z], stuck)
            for z in _RING_ZONES
        }
        return self._build_output(
            rule.rule_version, states,
            excluded=tuple(z for z in _RING_ZONES if z in excluded),
        )

    def merge_outputs(
        self,
        outputs: Sequence[TowerReductionOutput],
        rule: DairyRuleVersion,
        excluded_ring_zones: Sequence[str] = (),
        stuck_fields: Sequence[tuple[str, str]] = (),
    ) -> TowerReductionOutput:
        """Combine multiple sharded or micro-batch reduction outputs deterministically."""
        excluded = frozenset(excluded_ring_zones)
        stuck = frozenset(stuck_fields)
        merged = {z: _empty_ring_state(z, rule.rule_version) for z in _RING_ZONES}
        for out in outputs:
            for z in _RING_ZONES:
                if z in excluded:
                    continue
                state = out.ring_states[z]
                if (z, "exhaust") in stuck:
                    state = self._zero_ring_field_state(state, "exhaust")
                if (z, "speck") in stuck:
                    state = self._zero_ring_field_state(state, "speck")
                merged[z] = self.merge_ring_states(merged[z], state)
        return self._build_output(
            rule.rule_version, merged,
            excluded=tuple(z for z in _RING_ZONES if z in excluded),
        )

    def _zero_ring_field_state(
        self, state: RingAccumulatorState, field_name: str
    ) -> RingAccumulatorState:
        if field_name == "exhaust":
            return RingAccumulatorState(
                ring_zone=state.ring_zone,
                rule_version=state.rule_version,
                count=state.count,
                moisture_mean_dd=state.moisture_mean_dd,
                moisture_ssq_dd=state.moisture_ssq_dd,
                norm_moisture_mean_dd=state.norm_moisture_mean_dd,
                norm_moisture_ssq_dd=state.norm_moisture_ssq_dd,
                enthalpy_mean_dd=state.enthalpy_mean_dd,
                exhaust_delta_sum_dd=_ZERO_DD,
                speck_sum_dd=state.speck_sum_dd,
                exhaust_valid_count=0,
                speck_valid_count=state.speck_valid_count,
            )
        return RingAccumulatorState(
            ring_zone=state.ring_zone,
            rule_version=state.rule_version,
            count=state.count,
            moisture_mean_dd=state.moisture_mean_dd,
            moisture_ssq_dd=state.moisture_ssq_dd,
            norm_moisture_mean_dd=state.norm_moisture_mean_dd,
            norm_moisture_ssq_dd=state.norm_moisture_ssq_dd,
            enthalpy_mean_dd=state.enthalpy_mean_dd,
            exhaust_delta_sum_dd=state.exhaust_delta_sum_dd,
            speck_sum_dd=_ZERO_DD,
            exhaust_valid_count=state.exhaust_valid_count,
            speck_valid_count=0,
        )

    def zero_ring_field(self, ring_zone: str, field_name: str) -> None:
        """Zero one field's accumulators when its sensor latches as stuck.

        Applied to both the effective and unfenced cumulative states so every
        ingestion mode (which latches at the same logical point) converges to
        identical sufficient statistics without retaining reading history.
        """
        if field_name not in ("exhaust", "speck"):
            raise ValueError(f"Unknown guarded field: {field_name}")
        self._ring_states[ring_zone] = self._zero_ring_field_state(
            self._ring_states[ring_zone], field_name
        )
        self._global_states[ring_zone] = self._zero_ring_field_state(
            self._global_states[ring_zone], field_name
        )

    def apply_global_shard(
        self,
        batch_key: str,
        samples: Sequence[ReducibleSample],
        rule: DairyRuleVersion,
        stuck_fields: Sequence[tuple[str, str]] = (),
    ) -> TowerReductionOutput:
        """Merge a shard into the unfenced cumulative state (all rings).

        ``stuck_fields`` lists ``(ring_zone, field_name)`` pairs whose field is
        masked at leaf fold time, giving identical results across single,
        micro-batch, whole-batch, shuffled, and sharded ingestion.
        """
        if rule.rule_version != self._rule_version:
            self.reset_for_rule(rule)
        shard_out = self.reduce_batch(samples, rule, stuck_fields=stuck_fields)
        for z in _RING_ZONES:
            self._global_states[z] = self.merge_ring_states(
                self._global_states[z], shard_out.ring_states[z]
            )
        return self._build_output(rule.rule_version, self._global_states)

    def current_global_output(self) -> TowerReductionOutput:
        """Snapshot of the unfenced cumulative state across every ring."""
        return self._build_output(self._rule_version, self._global_states)

    def apply_streaming_shard(
        self,
        batch_key: str,
        samples: Sequence[ReducibleSample],
        rule: DairyRuleVersion,
        excluded_ring_zones: Sequence[str] = (),
        stuck_fields: Sequence[tuple[str, str]] = (),
    ) -> TowerReductionOutput:
        """Merge a new micro-batch into bounded streaming ring state."""
        if rule.rule_version != self._rule_version:
            self.reset_for_rule(rule)
        excluded = frozenset(excluded_ring_zones)
        shard_out = self.reduce_batch(
            samples, rule,
            excluded_ring_zones=excluded, stuck_fields=stuck_fields,
        )
        for z in _RING_ZONES:
            if z in excluded:
                continue
            self._ring_states[z] = self.merge_ring_states(
                self._ring_states[z], shard_out.ring_states[z]
            )
        self._recent_shard_states.append((batch_key, dict(shard_out.ring_states)))
        return self._build_output(
            rule.rule_version, self._ring_states,
            excluded=tuple(z for z in _RING_ZONES if z in excluded),
        )

    def retract_shard(
        self,
        batch_key: str,
        shard_samples: Sequence[ReducibleSample],
        rule: DairyRuleVersion,
        excluded_ring_zones: Sequence[str] = (),
        stuck_fields: Sequence[tuple[str, str]] = (),
    ) -> RetractionResult:
        """Exact inverse retraction of a previously committed late shard."""
        if rule.rule_version != self._rule_version:
            raise ValueError(
                f"Cannot retract under rule v{rule.rule_version}; active is v{self._rule_version}"
            )
        excluded = frozenset(excluded_ring_zones)
        shard_out = self.reduce_batch(
            shard_samples, rule,
            excluded_ring_zones=excluded, stuck_fields=stuck_fields,
        )
        retracted_total = 0
        for z in _RING_ZONES:
            if z in excluded:
                continue
            cur, rem = self._ring_states[z], shard_out.ring_states[z]
            if rem.count == 0:
                continue
            if rem.count > cur.count:
                raise ValueError(f"Retraction count exceeds state for ring {z}")
            retracted_total += rem.count
            m_mean, m_ssq = _retract_mean_ssq(
                cur.count, cur.moisture_mean_dd, cur.moisture_ssq_dd,
                rem.count, rem.moisture_mean_dd, rem.moisture_ssq_dd,
            )
            nm_mean, nm_ssq = _retract_mean_ssq(
                cur.count, cur.norm_moisture_mean_dd, cur.norm_moisture_ssq_dd,
                rem.count, rem.norm_moisture_mean_dd, rem.norm_moisture_ssq_dd,
            )
            e_mean, _ = _retract_mean_ssq(
                cur.count, cur.enthalpy_mean_dd, _ZERO_DD, rem.count, rem.enthalpy_mean_dd, _ZERO_DD
            )
            self._ring_states[z] = RingAccumulatorState(
                z, cur.rule_version, cur.count - rem.count,
                m_mean, m_ssq, nm_mean, nm_ssq, e_mean,
                _dd_sub(cur.exhaust_delta_sum_dd, rem.exhaust_delta_sum_dd),
                _dd_sub(cur.speck_sum_dd, rem.speck_sum_dd),
                max(0, cur.exhaust_valid_count - rem.exhaust_valid_count),
                max(0, cur.speck_valid_count - rem.speck_valid_count),
            )
            gcur = self._global_states[z]
            if rem.count <= gcur.count:
                g_mean, g_ssq = _retract_mean_ssq(
                    gcur.count, gcur.moisture_mean_dd, gcur.moisture_ssq_dd,
                    rem.count, rem.moisture_mean_dd, rem.moisture_ssq_dd,
                )
                gn_mean, gn_ssq = _retract_mean_ssq(
                    gcur.count, gcur.norm_moisture_mean_dd, gcur.norm_moisture_ssq_dd,
                    rem.count, rem.norm_moisture_mean_dd, rem.norm_moisture_ssq_dd,
                )
                ge_mean, _ = _retract_mean_ssq(
                    gcur.count, gcur.enthalpy_mean_dd, _ZERO_DD,
                    rem.count, rem.enthalpy_mean_dd, _ZERO_DD,
                )
                self._global_states[z] = RingAccumulatorState(
                    z, gcur.rule_version, gcur.count - rem.count,
                    g_mean, g_ssq, gn_mean, gn_ssq, ge_mean,
                    _dd_sub(gcur.exhaust_delta_sum_dd, rem.exhaust_delta_sum_dd),
                    _dd_sub(gcur.speck_sum_dd, rem.speck_sum_dd),
                    max(0, gcur.exhaust_valid_count - rem.exhaust_valid_count),
                    max(0, gcur.speck_valid_count - rem.speck_valid_count),
                )
        return RetractionResult(
            batch_key, rule.rule_version, retracted_total,
            self._build_output(rule.rule_version, self._ring_states),
        )

    def current_output(
        self, excluded_ring_zones: Sequence[str] = ()
    ) -> TowerReductionOutput:
        """Return a snapshot view of the bounded streaming tower state."""
        excluded = frozenset(excluded_ring_zones)
        return self._build_output(
            self._rule_version, self._ring_states,
            excluded=tuple(z for z in _RING_ZONES if z in excluded),
        )

    def _serialize_states(self, states: dict[str, RingAccumulatorState]) -> dict[str, Any]:
        return {
            z: {
                "count": st.count,
                "moisture_mean_dd": list(st.moisture_mean_dd),
                "moisture_ssq_dd": list(st.moisture_ssq_dd),
                "norm_moisture_mean_dd": list(st.norm_moisture_mean_dd),
                "norm_moisture_ssq_dd": list(st.norm_moisture_ssq_dd),
                "enthalpy_mean_dd": list(st.enthalpy_mean_dd),
                "exhaust_delta_sum_dd": list(st.exhaust_delta_sum_dd),
                "speck_sum_dd": list(st.speck_sum_dd),
                "exhaust_valid_count": st.exhaust_valid_count,
                "speck_valid_count": st.speck_valid_count,
            }
            for z, st in states.items()
        }

    def _deserialize_states(
        self, version: int, payload: dict[str, Any]
    ) -> dict[str, RingAccumulatorState]:
        states: dict[str, RingAccumulatorState] = {}
        for z in _RING_ZONES:
            raw = payload[z]
            states[z] = RingAccumulatorState(
                ring_zone=z,
                rule_version=version,
                count=int(raw["count"]),
                moisture_mean_dd=tuple(raw["moisture_mean_dd"]),
                moisture_ssq_dd=tuple(raw["moisture_ssq_dd"]),
                norm_moisture_mean_dd=tuple(raw["norm_moisture_mean_dd"]),
                norm_moisture_ssq_dd=tuple(raw["norm_moisture_ssq_dd"]),
                enthalpy_mean_dd=tuple(raw["enthalpy_mean_dd"]),
                exhaust_delta_sum_dd=tuple(raw["exhaust_delta_sum_dd"]),
                speck_sum_dd=tuple(raw["speck_sum_dd"]),
                exhaust_valid_count=int(raw.get("exhaust_valid_count", raw["count"])),
                speck_valid_count=int(raw.get("speck_valid_count", raw["count"])),
            )
        return states

    def export_checkpoint(self) -> dict[str, Any]:
        """Serialize constant-size streaming ring state for WAL persistence."""
        return {
            "rule_version": self._rule_version,
            "ring_states": self._serialize_states(self._ring_states),
            "global_states": self._serialize_states(self._global_states),
        }

    def load_checkpoint(self, payload: dict[str, Any]) -> None:
        """Rebuild streaming ring state from a WAL checkpoint."""
        version = int(payload["rule_version"])
        self._rule_version = version
        self._ring_states = self._deserialize_states(version, payload["ring_states"])
        if "global_states" in payload:
            self._global_states = self._deserialize_states(
                version, payload["global_states"]
            )
        else:
            # Backward-compatible resume for older checkpoints lacking the
            # unfenced global view.
            self._global_states = self._deserialize_states(
                version, payload["ring_states"]
            )
        self._recent_shard_states.clear()

    def _build_output(
        self,
        rule_version: int,
        states: dict[str, RingAccumulatorState],
        excluded: tuple[str, ...] = (),
    ) -> TowerReductionOutput:
        summaries = {z: states[z].to_summary() for z in _RING_ZONES}
        total = sum(0 if z in excluded else states[z].count for z in _RING_ZONES)
        return TowerReductionOutput(
            rule_version=rule_version,
            total_valid_count=total,
            ring_states=dict(states),
            ring_summaries=summaries,
            excluded_ring_zones=excluded,
        )
