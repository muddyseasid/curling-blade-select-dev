"""Unit tests for blade_parity_bench six-mode parity, fault replay, and benchmarks."""

from __future__ import annotations

import unittest

from curling_blade_select.blade_parity_bench import (
    BladeParityBenchService,
    generate_curling_candidates,
)
from curling_blade_select.pipeline import BladeSelectPipeline


class TestBladeParityBench(unittest.TestCase):
    """Tests six-mode parity verification, cross-module rollback, and linear memory scaling."""

    def test_six_mode_parity_exact_match_across_all_modes(self) -> None:
        svc = BladeParityBenchService(num_shards=4)
        report = svc.verify_six_mode_parity(
            raw_records=generate_curling_candidates(count=24, seed=1524),
            top_k=5,
            micro_batch_size=4,
            seed=1524,
        )
        self.assertTrue(report.all_modes_equal)
        self.assertEqual(report.mismatches, ())
        self.assertEqual(len(report.snapshots), 6)
        modes = {snap.mode for snap in report.snapshots}
        self.assertEqual(modes, {"full", "single", "micro", "shuffled", "sharded", "padded"})

    def test_six_mode_parity_holds_for_odd_batch_size_and_single_micro_chunk(self) -> None:
        svc = BladeParityBenchService(num_shards=3)
        report = svc.verify_six_mode_parity(
            raw_records=generate_curling_candidates(count=13, seed=2026),
            top_k=4,
            micro_batch_size=3,
            seed=77,
        )
        self.assertTrue(report.all_modes_equal)
        self.assertEqual(len(report.snapshots[0].top_k_keys), 4)

    def test_fault_replay_passes_parity_retraction_idempotency_and_rollback(self) -> None:
        svc = BladeParityBenchService(num_shards=4)
        report = svc.run_fault_replay(seed=1524)
        self.assertTrue(report.passed)
        self.assertTrue(report.six_mode_parity_ok)
        self.assertTrue(report.retraction_exact_ok)
        self.assertTrue(report.rollback_fencing_ok)
        self.assertTrue(report.idempotent_replay_ok)

    def test_pipeline_cross_module_atomic_rollback_fences_all_subsystems(self) -> None:
        pipe = BladeSelectPipeline(db_path=":memory:")
        try:
            cands_1 = generate_curling_candidates(count=16, seed=11)
            cands_2 = generate_curling_candidates(count=16, seed=22)
            cands_2.append(
                {
                    "rink_sheet": "sheet_frosted",
                    "blade_sku": "frost_blade_1",
                    "pass_seq": 9,
                    "bevel_angle_deg": 38.0,
                    "steel_hardness_hrc": 60.0,
                    "ice_temp_c": -3.5,
                    "pebble_mm": 2.0,
                    "hog_time_s": 15.1,
                    "measured_ts": 1700000900,
                    "humidity_pct": 85.0,
                    "frost_index": 5.5,
                }
            )
            res_1 = pipe.select_batch("g1_batch", cands_1, top_k=4)
            pipe.select_batch("g2_batch", cands_2, top_k=4)
            self.assertEqual(pipe.store.current_generation(), 2)
            self.assertIn("sheet_frosted", pipe.frost_gate.quarantined_sheets)

            rb = pipe.rollback_generation(1)
            self.assertEqual(rb["active_generation"], 1)
            self.assertEqual(pipe.normalizer.current_generation, 1)
            self.assertEqual(pipe.folder.current_generation, 1)
            self.assertEqual(pipe.stepper.current_generation, 1)
            self.assertEqual(pipe.frost_gate.active_version, 1)
            self.assertEqual(pipe.frost_gate.quarantined_sheets, ())
            self.assertEqual(pipe.stepper.weights.to_dict(), res_1["weights"])
        finally:
            pipe.close()

    def test_memory_benchmark_reports_bounded_tracemalloc_footprint(self) -> None:
        svc = BladeParityBenchService(num_shards=4)
        small = svc.run_memory_benchmark(items=60, batches=3, seed=1524)
        larger = svc.run_memory_benchmark(items=180, batches=6, seed=1524)
        self.assertEqual(small.total_items, 60)
        self.assertEqual(larger.total_items, 180)
        self.assertGreater(larger.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(larger.p95_batch_ms, 0.0)
        self.assertLess(larger.peak_memory_kib, 10240.0)
        # Peak memory grows sub-quadratically (linear/bounded per batch).
        self.assertLess(larger.peak_memory_kib, small.peak_memory_kib * 4.0 + 256.0)

    def test_benchmark_rejects_non_positive_arguments(self) -> None:
        svc = BladeParityBenchService()
        with self.assertRaises(ValueError):
            svc.run_memory_benchmark(items=0, batches=2)
        with self.assertRaises(ValueError):
            svc.run_memory_benchmark(items=20, batches=0)


if __name__ == "__main__":
    unittest.main()
