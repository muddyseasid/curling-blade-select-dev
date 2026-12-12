"""Unit tests for sheet_shard_fold fixed-point integer reduction and retraction."""

from __future__ import annotations

import random
import unittest

from curling_blade_select.pebble_drag_norm.contracts import NormalizedBlade
from curling_blade_select.sheet_shard_fold import (
    MICRO_DRAG_SCALE,
    RankingWeights,
    SheetShardFolder,
    merge_shard_states,
    quantize_micro_drag,
)


def _norm_blade(
    sheet: str,
    sku: str,
    pass_seq: int,
    shard_id: int,
    bevel_z: float,
    hardness_z: float,
    drag_z: float,
    curl_z: float,
) -> NormalizedBlade:
    return NormalizedBlade(
        rink_sheet=sheet,
        blade_sku=sku,
        pass_seq=pass_seq,
        shard_id=shard_id,
        bevel_z=bevel_z,
        hardness_z=hardness_z,
        pebble_drag_z=drag_z,
        curl_swing_z=curl_z,
        raw_drag_coeff=9.0 + drag_z,
        raw_curl_swing=9.5 + curl_z,
        humidity_pct=45.0,
        frost_index=0.8,
        measured_ts=1700000000 + pass_seq,
    )


class TestSheetShardFold(unittest.TestCase):
    """Tests 10^11 fixed-point associative reduction, Top-K tie-breaks, and retraction."""

    def _sample_blades(self) -> list[NormalizedBlade]:
        return [
            _norm_blade("sheet_a", "iceking_42", 1, 0, 0.85, 0.42, 1.15, 0.60),
            _norm_blade("sheet_b", "nordic_38", 1, 1, -0.35, 0.90, 0.45, 0.80),
            _norm_blade("sheet_c", "kelvin_45", 2, 2, 0.25, -0.50, 0.95, 0.30),
            _norm_blade("sheet_d", "granite_40", 3, 3, 0.65, 0.30, -0.10, 0.75),
            _norm_blade("sheet_a", "pebblepro_36", 2, 1, 0.12, 0.18, 0.72, -0.20),
            _norm_blade("sheet_b", "iceking_42", 4, 2, 1.05, 0.55, 0.88, 0.44),
        ]

    def test_quantize_uses_exact_1e11_scale(self) -> None:
        self.assertEqual(MICRO_DRAG_SCALE, 10**11)
        self.assertEqual(quantize_micro_drag(1.25), 125_000_000_000)
        self.assertEqual(quantize_micro_drag(-0.5), -50_000_000_000)

    def test_single_micro_full_shuffled_sharded_exact_parity(self) -> None:
        blades = self._sample_blades()
        weights = RankingWeights()
        folder = SheetShardFolder()

        full_state = folder.fold_batch(blades, weights=weights, generation=0)

        single_states = [
            folder.fold_batch([b], weights=weights, shard_id=b.shard_id, generation=0)
            for b in blades
        ]
        merged_single = merge_shard_states(single_states, generation=0)

        micro_states = [
            folder.fold_batch(blades[i : i + 2], weights=weights, shard_id=i, generation=0)
            for i in range(0, len(blades), 2)
        ]
        merged_micro = merge_shard_states(micro_states, generation=0)

        shuffled = list(blades)
        random.Random(1524).shuffle(shuffled)
        shuffled_state = folder.fold_batch(shuffled, weights=weights, generation=0)

        _, sharded_state = folder.fold_by_shards(blades, weights=weights, generation=0)

        for candidate_state in (merged_single, merged_micro, shuffled_state, sharded_state):
            self.assertEqual(candidate_state.fold_digest, full_state.fold_digest)
            self.assertEqual(candidate_state.total_score_micro, full_state.total_score_micro)
            self.assertEqual(candidate_state.feature_sums_micro, full_state.feature_sums_micro)

    def test_deterministic_tie_breaking_in_top_k(self) -> None:
        tied = [
            _norm_blade("sheet_c", "beta_sku", 2, 0, 0.5, 0.5, 0.5, 0.5),
            _norm_blade("sheet_a", "alpha_sku", 3, 1, 0.5, 0.5, 0.5, 0.5),
            _norm_blade("sheet_a", "alpha_sku", 1, 2, 0.5, 0.5, 0.5, 0.5),
            _norm_blade("sheet_b", "alpha_sku", 1, 3, 0.5, 0.5, 0.5, 0.5),
        ]
        folder = SheetShardFolder()
        state = folder.fold_batch(tied, weights=RankingWeights(), generation=0)
        ranked = folder.select_top_k(state, top_k=4)
        ordered_keys = [(r.blade_sku, r.rink_sheet, r.pass_seq) for r in ranked]
        self.assertEqual(
            ordered_keys,
            [
                ("alpha_sku", "sheet_a", 1),
                ("alpha_sku", "sheet_a", 3),
                ("alpha_sku", "sheet_b", 1),
                ("beta_sku", "sheet_c", 2),
            ],
        )

    def test_late_blade_retraction_matches_fresh_fold_exactly(self) -> None:
        blades = self._sample_blades()
        weights = RankingWeights()
        folder = SheetShardFolder()
        full = folder.fold_batch(blades, weights=weights, generation=0)
        drop_keys = [blades[1].canonical_key(), blades[4].canonical_key()]
        retracted = folder.retract_blades(full, drop_keys)

        fresh_blades = [b for b in blades if b.canonical_key() not in set(drop_keys)]
        fresh = folder.fold_batch(fresh_blades, weights=weights, generation=0)
        self.assertEqual(retracted.fold_digest, fresh.fold_digest)
        self.assertEqual(retracted.total_score_micro, fresh.total_score_micro)
        self.assertEqual(retracted.feature_sums_micro, fresh.feature_sums_micro)
        self.assertEqual(retracted.sheet_counts, fresh.sheet_counts)

    def test_select_top_k_excludes_quarantined_sheets(self) -> None:
        blades = self._sample_blades()
        folder = SheetShardFolder()
        state = folder.fold_batch(blades, weights=RankingWeights(), generation=0)
        ranked = folder.select_top_k(state, top_k=6, quarantined_sheets=["sheet_a", "sheet_b"])
        self.assertTrue(all(r.rink_sheet not in {"sheet_a", "sheet_b"} for r in ranked))
        self.assertEqual(len(ranked), 2)

    def test_rollback_discards_future_fold_states(self) -> None:
        blades = self._sample_blades()
        folder = SheetShardFolder()
        folder.fold_batch(blades[:3], weights=RankingWeights(), generation=0)
        folder.fold_batch(blades, weights=RankingWeights(), generation=1)
        folder.fold_batch(blades, weights=RankingWeights(), generation=2)
        dropped = folder.rollback_to_generation(1)
        self.assertEqual(dropped, 1)
        self.assertEqual(folder.current_generation, 1)
        self.assertIsNotNone(folder.active_state)


if __name__ == "__main__":
    unittest.main()
