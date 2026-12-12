"""Unit tests for curl_rank_step warm-restart clipped gradient accumulation."""

from __future__ import annotations

import unittest

from curling_blade_select.curl_rank_step import (
    CurlRankStepAccumulator,
    RankStepConfig,
    StaleGenerationError,
    compute_warm_restart_lr,
)
from curling_blade_select.pebble_drag_norm.contracts import NormalizedBlade
from curling_blade_select.sheet_shard_fold import RankingWeights, SheetShardFolder


def _scored_entries() -> list[NormalizedBlade]:
    return [
        NormalizedBlade("sheet_a", "sku_1", 1, 0, 1.2, 0.3, 0.9, 0.4, 9.2, 9.4, 45.0, 0.5, 100),
        NormalizedBlade("sheet_b", "sku_2", 1, 1, -0.8, 1.1, 0.2, 0.7, 8.7, 9.8, 46.0, 0.9, 105),
        NormalizedBlade("sheet_c", "sku_3", 2, 2, 0.4, -0.6, 1.3, -0.2, 9.6, 8.9, 44.0, 0.6, 110),
        NormalizedBlade("sheet_d", "sku_4", 2, 3, 0.9, 0.7, -0.5, 1.1, 8.2, 10.1, 47.0, 0.7, 115),
    ]


class TestCurlRankStep(unittest.TestCase):
    """Tests micro-batch gradient parity, clipping, warm restarts, and rollback wipe."""

    def test_micro_batch_accumulation_matches_full_batch_exactly(self) -> None:
        folder = SheetShardFolder()
        weights = RankingWeights()
        blades = _scored_entries()
        full_state = folder.fold_batch(blades, weights=weights, generation=0)

        acc_full = CurlRankStepAccumulator(initial_weights=weights)
        acc_full.stage_fold_state(full_state, generation=0)
        out_full = acc_full.apply_step(generation=0)

        acc_micro = CurlRankStepAccumulator(initial_weights=weights)
        for idx in range(0, len(blades), 2):
            sub_state = folder.fold_batch(blades[idx : idx + 2], weights=weights, shard_id=idx)
            acc_micro.stage_fold_state(sub_state, generation=0)
        out_micro = acc_micro.apply_step(generation=0)

        self.assertEqual(out_full.weights, out_micro.weights)
        self.assertEqual(out_full.weights_digest, out_micro.weights_digest)
        self.assertEqual(out_full.clipped_gradients, out_micro.clipped_gradients)

    def test_coordinate_clipping_caps_extreme_target_gradients(self) -> None:
        folder = SheetShardFolder()
        blades = _scored_entries()
        state = folder.fold_batch(blades, weights=RankingWeights(), generation=0)
        cfg = RankStepConfig(coordinate_clip=0.15)
        acc = CurlRankStepAccumulator(config=cfg)
        extreme_targets = {e.canonical_key(): 500.0 for e in state.entries}
        acc.stage_fold_state(state, generation=0, target_scores=extreme_targets)
        out = acc.apply_step(generation=0)
        for val in out.clipped_gradients.values():
            self.assertLessEqual(abs(val), 0.15 + 1e-12)

    def test_warm_restart_cosine_schedule_cycles_periodically(self) -> None:
        cfg = RankStepConfig(base_learning_rate=0.08, min_learning_rate=0.01, restart_period=4)
        lr0 = compute_warm_restart_lr(0, cfg)
        lr2 = compute_warm_restart_lr(2, cfg)
        lr4 = compute_warm_restart_lr(4, cfg)
        self.assertAlmostEqual(lr0, 0.08, places=8)
        self.assertLess(lr2, lr0)
        self.assertAlmostEqual(lr4, lr0, places=8)

    def test_generation_fence_rejects_stale_stage_and_step(self) -> None:
        folder = SheetShardFolder()
        state = folder.fold_batch(_scored_entries(), weights=RankingWeights(), generation=0)
        acc = CurlRankStepAccumulator()
        acc.stage_fold_state(state, generation=0)
        acc.apply_step(generation=0)
        self.assertEqual(acc.current_generation, 1)
        with self.assertRaises(StaleGenerationError):
            acc.stage_fold_state(state, generation=0)
        with self.assertRaises(StaleGenerationError):
            acc.apply_step(generation=0)

    def test_rollback_wipes_staged_buffers_and_restores_weights(self) -> None:
        folder = SheetShardFolder()
        state = folder.fold_batch(_scored_entries(), weights=RankingWeights(), generation=0)
        acc = CurlRankStepAccumulator()
        acc.stage_fold_state(state, generation=0)
        out1 = acc.apply_step(generation=0)

        acc.stage_fold_state(state, generation=1)
        out2 = acc.apply_step(generation=1)
        self.assertNotEqual(out1.weights, out2.weights)

        # Stage uncommitted gradients in generation 2 before rolling back to generation 1.
        acc.stage_fold_state(state, generation=2)
        self.assertGreater(acc.staged_summary().staged_count, 0)

        acc.rollback_to_generation(1)
        self.assertEqual(acc.current_generation, 1)
        self.assertEqual(acc.weights, out1.weights)
        self.assertEqual(acc.staged_summary().staged_count, 0)
        self.assertTrue(all(v == 0 for v in acc.staged_summary().grad_sums_micro.values()))

    def test_empty_staged_step_preserves_weights_and_advances_generation(self) -> None:
        initial = RankingWeights()
        acc = CurlRankStepAccumulator(initial_weights=initial)
        out = acc.apply_step(generation=0)
        self.assertEqual(out.weights, initial)
        self.assertEqual(out.sample_count, 0)
        self.assertEqual(out.generation, 1)


if __name__ == "__main__":
    unittest.main()
