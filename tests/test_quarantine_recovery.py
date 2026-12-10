"""Tests for stateful ring quarantine hysteresis, recovery, and pipeline fencing."""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import unittest

from spray_milk_reduce.atomizer_run_feed import SpraySample
from spray_milk_reduce.dairy_snap_wal import DairyRuleVersion
from spray_milk_reduce.http_api import SprayApiRouter
from spray_milk_reduce.pipeline import SprayMilkPipeline
from spray_milk_reduce.powder_humid_norm import PowderHumidNormService
from spray_milk_reduce.scorch_drift_fence import RingQuarantineManager
from spray_milk_reduce.tower_ring_reduce import TowerRingReduceService

_RULE = DairyRuleVersion(rule_version=1)


def _sample(sid: str, zone: str, ts: int, speck: float,
            moisture: float = 3.3, exhaust: float = 87.0) -> SpraySample:
    return SpraySample(
        sid, "NZ-01", zone, ts, moisture, 1_000_000_520.0, exhaust, speck
    )


def _scorch_batch(prefix: str, base_ts: int) -> list[SpraySample]:
    return [
        _sample(f"{prefix}-U", "upper", base_ts, 1.0, moisture=3.2, exhaust=86.0),
        _sample(f"{prefix}-M", "middle", base_ts + 1, 1.1, moisture=3.1, exhaust=85.0),
        _sample(f"{prefix}-L1", "lower", base_ts + 2, 9.5, moisture=3.8, exhaust=96.0),
        _sample(f"{prefix}-L2", "lower", base_ts + 3, 9.2, moisture=3.7, exhaust=96.0),
    ]


def _healthy_batch(prefix: str, base_ts: int) -> list[SpraySample]:
    return [
        _sample(f"{prefix}-U", "upper", base_ts, 1.0, moisture=3.2, exhaust=86.0),
        _sample(f"{prefix}-M", "middle", base_ts + 1, 1.1, moisture=3.1, exhaust=85.0),
        _sample(f"{prefix}-L1", "lower", base_ts + 2, 1.5, moisture=3.3, exhaust=87.0),
        _sample(f"{prefix}-L2", "lower", base_ts + 3, 1.4, moisture=3.2, exhaust=88.0),
    ]


class TestRingQuarantineManager(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = PowderHumidNormService()
        self.reducer = TowerRingReduceService(rule_version=1)
        self.manager = RingQuarantineManager(recovery_threshold=3)

    def _reduce(self, key: str, samples: list[SpraySample]):
        normed = self.norm.normalize_batch(key, samples, _RULE)
        return self.reducer.reduce_batch(normed.samples, _RULE)

    def test_quarantine_then_hysteresis_recovery_needs_threshold(self) -> None:
        scorch = self._reduce("scorch", _scorch_batch("s", 1000))
        _, decision = self.manager.evaluate("b-scorch", scorch, _RULE)
        self.assertEqual(decision.quarantined_rings, ("lower",))
        self.assertEqual(
            [a.ring_zone for a in decision.newly_quarantined], ["lower"]
        )

        # Two healthy batches are not enough to release the ring.
        for i in range(2):
            healthy = self._reduce(f"h{i}", _healthy_batch(f"h{i}", 2000 + i * 10))
            _, decision = self.manager.evaluate(f"b-h{i}", healthy, _RULE)
            self.assertIn("lower", decision.quarantined_rings)
            self.assertEqual(decision.ring_states["lower"].healthy_streak, i + 1)
            self.assertEqual(decision.recovered, ())

        # The third consecutive healthy batch releases it (system-decided).
        healthy = self._reduce("h2", _healthy_batch("h2", 2200))
        _, decision = self.manager.evaluate("b-h2", healthy, _RULE)
        self.assertEqual(decision.quarantined_rings, ())
        self.assertEqual([r.ring_zone for r in decision.recovered], ["lower"])

    def test_one_bad_batch_resets_recovery_streak(self) -> None:
        scorch = self._reduce("scorch", _scorch_batch("s", 1000))
        self.manager.evaluate("b-scorch", scorch, _RULE)
        for i in range(2):
            healthy = self._reduce(f"h{i}", _healthy_batch(f"h{i}", 2000 + i))
            self.manager.evaluate(f"b-h{i}", healthy, _RULE)
        self.assertEqual(self.manager.current_states()["lower"].healthy_streak, 2)

        relapse = self._reduce("rel", _scorch_batch("r", 3000))
        _, decision = self.manager.evaluate("b-rel", relapse, _RULE)
        self.assertIn("lower", decision.quarantined_rings)
        self.assertEqual(decision.ring_states["lower"].healthy_streak, 0)

    def test_peek_does_not_advance_lifecycle(self) -> None:
        scorch = self._reduce("scorch", _scorch_batch("s", 1000))
        self.manager.peek(scorch, _RULE)
        self.assertEqual(self.manager.quarantined_rings(), ())


class TestPipelineScorchDisposition(unittest.TestCase):
    def _router(self) -> SprayApiRouter:
        pipeline = SprayMilkPipeline(":memory:", recovery_threshold=3)
        return SprayApiRouter(pipeline), pipeline

    def test_scorch_ring_excluded_from_moisture_and_temp_control(self) -> None:
        router, pipeline = self._router()
        try:
            req = {
                "batch_key": "scorch-1",
                "watermark_ms": 5_000,
                "samples": [s.to_dict() for s in _scorch_batch("s", 1000)],
            }
            status, body = router.dispatch(
                "POST", "/api/v1/spray/runs", json.dumps(req).encode()
            )
            self.assertEqual(status, 200)
            self.assertEqual(body["quarantined_ring_zones"], ["lower"])
            self.assertIn("scorch_disposition", body)
            self.assertIn("reading_quality", body)
            # The scorched lower cone contributes no moisture aggregation.
            self.assertEqual(body["ring_summaries"]["lower"]["count"], 0)
            self.assertEqual(
                body["ring_summaries"]["upper"]["count"], 1
            )
        finally:
            pipeline.close()

    def test_end_to_end_recovery_then_relapse(self) -> None:
        router, pipeline = self._router()
        try:
            def post(key: str, samples: list[SpraySample], wm: int):
                req = {
                    "batch_key": key,
                    "watermark_ms": wm,
                    "samples": [s.to_dict() for s in samples],
                }
                return router.dispatch(
                    "POST", "/api/v1/spray/runs", json.dumps(req).encode()
                )

            post("b1", _scorch_batch("s", 1000), 5000)
            for i in range(3):
                _, body = post(f"h{i}", _healthy_batch(f"h{i}", 6000 + i * 100), 9000 + i * 100)
            self.assertEqual(body["quarantined_ring_zones"], [])
            self.assertEqual(
                [r["ring_zone"] for r in body["scorch_disposition"]["recovered"]],
                ["lower"],
            )
            # Relapse re-quarantines immediately.
            _, relapse = post("relapse", _scorch_batch("r", 20000), 25000)
            self.assertEqual(relapse["quarantined_ring_zones"], ["lower"])
        finally:
            pipeline.close()

    def test_idempotent_replay_does_not_move_quarantine_lifecycle(self) -> None:
        router, pipeline = self._router()
        try:
            req = {
                "batch_key": "once",
                "watermark_ms": 5000,
                "samples": [s.to_dict() for s in _scorch_batch("s", 1000)],
            }
            encoded = json.dumps(req).encode()
            _, first = router.dispatch("POST", "/api/v1/spray/runs", encoded)
            self.assertFalse(first["idempotent_replay"])
            _, replay = router.dispatch("POST", "/api/v1/spray/runs", encoded)
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["scorch_disposition"]["newly_quarantined"], [])
            self.assertEqual(replay["quarantined_ring_zones"], ["lower"])
        finally:
            pipeline.close()

    def test_restart_resume_matches_continuous_run(self) -> None:
        batches = [
            (f"batch-{i}", _healthy_batch(f"c{i}", 1000 + i * 100))
            for i in range(6)
        ]
        watermark = 20_000
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "resume.db")
            continuous = SprayMilkPipeline(db)
            for key, samples in batches:
                continuous.ingest_batch(key, samples, watermark)
            cont_state = continuous.get_state()
            continuous.close()

            cut = 3
            first = SprayMilkPipeline(db)
            for key, samples in batches[:cut]:
                first.ingest_batch(key, samples, watermark)
            first.close()

            resumed = SprayMilkPipeline(db)
            for key, samples in batches[cut:]:
                resumed.ingest_batch(key, samples, watermark)
            res_state = resumed.get_state()
            resumed.close()

        for zone in ("upper", "middle", "lower"):
            self.assertEqual(
                cont_state["tower_reduction"]["rings"][zone]["count"],
                res_state["tower_reduction"]["rings"][zone]["count"],
            )
        self.assertEqual(
            cont_state["temp_control_state"], res_state["temp_control_state"]
        )
        self.assertEqual(
            cont_state["quarantined_ring_zones"],
            res_state["quarantined_ring_zones"],
        )

    def test_concurrent_submissions_are_serialized_and_idempotent(self) -> None:
        pipeline = SprayMilkPipeline(":memory:")
        try:
            errors: list[Exception] = []

            def fire(idx: int) -> None:
                try:
                    pipeline.ingest_batch(
                        f"concurrent-{idx}",
                        _healthy_batch(f"t{idx}", 1000 + idx),
                        9000,
                    )
                except Exception as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            threads = [threading.Thread(target=fire, args=(i,)) for i in range(16)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
            self.assertEqual(errors, [])
            audit = pipeline.get_audit()
            self.assertEqual(audit["commit_count"], 16)
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
