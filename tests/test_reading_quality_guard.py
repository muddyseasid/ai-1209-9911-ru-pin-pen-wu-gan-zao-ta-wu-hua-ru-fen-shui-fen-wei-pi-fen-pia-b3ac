"""Tests for field-level reading guard, stuck latching, and zero-contribution masks."""

from __future__ import annotations

import math
import unittest

from spray_milk_reduce.atomizer_run_feed import (
    AtomizerFeedService,
    FeedWindowPolicy,
    SpraySample,
)
from spray_milk_reduce.dairy_snap_wal import DairyRuleVersion
from spray_milk_reduce.powder_humid_norm import PowderHumidNormService
from spray_milk_reduce.reading_quality_guard import ReadingQualityGuardService
from spray_milk_reduce.tower_ring_reduce import TowerRingReduceService

_RULE = DairyRuleVersion(rule_version=1)


def _sample(sid: str, exhaust: float = 86.0, speck: float = 1.2,
            moisture: float = 3.3, zone: str = "lower", ts: int = 1000) -> SpraySample:
    return SpraySample(
        sid, "NZ-01", zone, ts, moisture, 1_000_000_520.0, exhaust, speck
    )


class TestReadingQualityGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = ReadingQualityGuardService()
        self.feed = AtomizerFeedService()
        self.policy = FeedWindowPolicy(watermark_ms=10_000)
        self.reducer = TowerRingReduceService(rule_version=1)

    def test_bad_exhaust_keeps_moisture_but_masks_tail_temperature(self) -> None:
        samples = [
            _sample("A", exhaust=math.nan),
            _sample("B", exhaust=-999.0),
            _sample("C", exhaust=88.0),
        ]
        filtered = self.feed.filter_and_order("b", samples, self.policy)
        # Whole samples survive because moisture & enthalpy are valid.
        self.assertEqual(len(filtered.valid_samples), 3)
        guarded = self.guard.guard_batch("b", filtered.valid_samples, _RULE)
        out = self.reducer.reduce_batch(guarded.samples, _RULE)
        low = out.ring_summaries["lower"]
        self.assertEqual(low.count, 3)
        self.assertEqual(low.exhaust_valid_count, 1)
        self.assertAlmostEqual(low.exhaust_delta_mean, (88.0 - 86.0) / 5.0, places=12)

    def test_speck_sentinel_is_field_masked_not_sample_dropped(self) -> None:
        samples = [_sample("A", speck=-999.0), _sample("B", speck=1.5)]
        filtered = self.feed.filter_and_order("b", samples, self.policy)
        guarded = self.guard.guard_batch("b", filtered.valid_samples, _RULE)
        out = self.reducer.reduce_batch(guarded.samples, _RULE)
        low = out.ring_summaries["lower"]
        self.assertEqual(low.count, 2)
        self.assertEqual(low.speck_valid_count, 1)
        self.assertAlmostEqual(low.speck_mean, 1.5, places=12)

    def test_stuck_exhaust_latches_and_zeroes_field(self) -> None:
        first = self.guard.guard_batch(
            "b1", [_sample("A", exhaust=91.0), _sample("B", exhaust=91.0)], _RULE
        )
        self.assertIn(("lower", "exhaust"), self.guard.latched_fields())
        self.assertTrue(first.quality_report.field_states["exhaust"]["lower"].stuck_detected)
        out = self.reducer.reduce_batch(
            first.samples, _RULE, stuck_fields=self.guard.latched_fields()
        )
        self.assertEqual(out.ring_summaries["lower"].exhaust_valid_count, 0)
        self.assertEqual(out.ring_summaries["lower"].exhaust_delta_mean, 0.0)
        # Moisture remains fully intact.
        self.assertEqual(out.ring_summaries["lower"].count, 2)

    def test_stuck_latch_is_order_and_partition_invariant(self) -> None:
        samples = [_sample(f"S{i}", exhaust=(91.0 if i % 2 == 0 else 91.0),
                           speck=1.0 + 0.1 * i, ts=1000 + i) for i in range(6)]

        def run_single() -> dict:
            guard = ReadingQualityGuardService()
            reducer = TowerRingReduceService(rule_version=1)
            for i, sample in enumerate(samples):
                gb = guard.guard_batch(f"s{i}", (sample,), _RULE)
                for ring, field in guard.stuck_events():
                    reducer.zero_ring_field(ring, field)
                reducer.apply_streaming_shard(
                    f"s{i}", gb.samples, _RULE, stuck_fields=guard.latched_fields()
                )
            return reducer.current_output().ring_summaries["lower"].to_dict()

        whole_guard = ReadingQualityGuardService()
        whole = whole_guard.guard_batch("whole", samples, _RULE)
        whole_out = self.reducer.reduce_batch(
            whole.samples, _RULE, stuck_fields=whole_guard.latched_fields()
        ).ring_summaries["lower"].to_dict()
        self.assertEqual(run_single(), whole_out)

    def test_non_mutating_guard_does_not_advance_trackers(self) -> None:
        samples = [_sample("A"), _sample("B")]
        before = self.guard.export_checkpoint()
        self.guard.guard_batch("peek", samples, _RULE, mutate=False)
        self.assertEqual(self.guard.export_checkpoint(), before)
        self.assertEqual(self.guard.stuck_events(), ())

    def test_primary_sentinel_still_rejects_whole_sample(self) -> None:
        bad = [_sample("A", moisture=-999.0), _sample("B")]
        filtered = self.feed.filter_and_order("b", bad, self.policy)
        self.assertEqual(len(filtered.valid_samples), 1)
        self.assertEqual(filtered.summary.masked_sentinel_count, 1)


if __name__ == "__main__":
    unittest.main()
