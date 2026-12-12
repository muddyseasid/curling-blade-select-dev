"""Unit tests for pebble_drag_norm shift-invariant two-pass anchor scaling."""

from __future__ import annotations

from decimal import Decimal
import unittest

from curling_blade_select.blade_cand_intake.contracts import BladeCandidate
from curling_blade_select.pebble_drag_norm import (
    PebbleDragNormalizer,
    compute_anchor_stats,
)


def _cand(
    sku: str,
    bevel: float,
    hardness: float,
    ice_temp: float,
    pebble: float,
    hog: float,
    pass_seq: int = 1,
) -> BladeCandidate:
    return BladeCandidate(
        rink_sheet="sheet_a",
        blade_sku=sku,
        pass_seq=pass_seq,
        bevel_angle_deg=bevel,
        steel_hardness_hrc=hardness,
        ice_temp_c=ice_temp,
        pebble_mm=pebble,
        hog_time_s=hog,
        measured_ts=1700000100 + pass_seq,
    )


class TestPebbleDragNorm(unittest.TestCase):
    """Tests anchor-centered scaling under large offsets, zero variance, and empty sheets."""

    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        base_vals = [Decimal("1.2"), Decimal("1.5"), Decimal("1.9"), Decimal("2.6")]
        shift = Decimal("1000000000")
        shifted_vals = [v + shift for v in base_vals]

        stats_base = compute_anchor_stats("pebble_drag", base_vals)
        stats_shifted = compute_anchor_stats("pebble_drag", shifted_vals)

        self.assertAlmostEqual(stats_base.variance, stats_shifted.variance, places=12)
        self.assertAlmostEqual(stats_base.std, stats_shifted.std, places=12)
        self.assertFalse(stats_shifted.is_zero_variance)

    def test_large_offset_candidate_transform_preserves_z_scores(self) -> None:
        normalizer = PebbleDragNormalizer()
        base_cands = [
            _cand("b1", 30.0, 58.0, -4.0, 1.5, 14.0, 1),
            _cand("b2", 34.0, 60.0, -4.5, 1.9, 15.2, 2),
            _cand("b3", 40.0, 62.0, -5.0, 2.4, 16.5, 3),
        ]
        offset = 1e9
        shifted_cands = [
            _cand(
                c.blade_sku,
                c.bevel_angle_deg + offset,
                c.steel_hardness_hrc + offset,
                c.ice_temp_c,
                c.pebble_mm + offset,
                c.hog_time_s + offset,
                c.pass_seq,
            )
            for c in base_cands
        ]
        _, norm_base = normalizer.fit_transform(base_cands, generation=0)
        _, norm_shift = PebbleDragNormalizer().fit_transform(shifted_cands, generation=0)
        for nb, ns in zip(norm_base, norm_shift):
            self.assertAlmostEqual(nb.bevel_z, ns.bevel_z, places=10)
            self.assertAlmostEqual(nb.hardness_z, ns.hardness_z, places=10)
            self.assertAlmostEqual(nb.pebble_drag_z, ns.pebble_drag_z, places=10)
            self.assertAlmostEqual(nb.curl_swing_z, ns.curl_swing_z, places=10)

    def test_zero_variance_metric_returns_zero_scaled_values(self) -> None:
        normalizer = PebbleDragNormalizer()
        identical = [
            _cand("b1", 36.0, 60.0, -4.5, 2.0, 15.0, 1),
            _cand("b2", 36.0, 60.0, -4.5, 2.0, 15.0, 2),
            _cand("b3", 36.0, 60.0, -4.5, 2.0, 15.0, 3),
        ]
        profile, normed = normalizer.fit_transform(identical, generation=0)
        for metric in profile.metrics.values():
            self.assertTrue(metric.is_zero_variance)
            self.assertEqual(metric.std, 0.0)
        for item in normed:
            self.assertEqual(item.bevel_z, 0.0)
            self.assertEqual(item.pebble_drag_z, 0.0)
            self.assertEqual(item.curl_swing_z, 0.0)

    def test_empty_sheet_returns_safe_zero_profile(self) -> None:
        normalizer = PebbleDragNormalizer()
        profile, normed = normalizer.fit_transform([], rink_sheet="sheet_empty", generation=0)
        self.assertEqual(profile.sample_count, 0)
        self.assertEqual(normed, ())
        for stat in profile.metrics.values():
            self.assertEqual(stat.count, 0)
            self.assertTrue(stat.is_zero_variance)

    def test_permutation_invariance_of_profile_and_transform(self) -> None:
        cands = [
            _cand("b1", 31.0, 57.5, -3.8, 1.4, 13.9, 1),
            _cand("b2", 37.5, 61.0, -4.6, 2.1, 15.3, 2),
            _cand("b3", 43.0, 63.5, -5.2, 2.6, 16.8, 3),
            _cand("b4", 34.2, 59.0, -4.1, 1.7, 14.6, 4),
        ]
        prof_a, norm_a = PebbleDragNormalizer().fit_transform(cands, generation=0)
        prof_b, norm_b = PebbleDragNormalizer().fit_transform(list(reversed(cands)), generation=0)
        self.assertEqual(prof_a.profile_digest, prof_b.profile_digest)
        self.assertEqual(norm_a, norm_b)

    def test_generation_fence_and_rollback_discard_future_profiles(self) -> None:
        normalizer = PebbleDragNormalizer()
        cands = [_cand("b1", 32.0, 59.0, -4.0, 1.6, 14.5, 1)]
        normalizer.fit_profile(cands, generation=0)
        normalizer.fit_profile(cands, generation=1)
        normalizer.fit_profile(cands, generation=2)
        with self.assertRaises(ValueError):
            normalizer.fit_profile(cands, generation=1)
        dropped = normalizer.rollback_to_generation(1)
        self.assertEqual(dropped, 1)
        self.assertEqual(normalizer.current_generation, 1)
        self.assertIsNotNone(normalizer.latest_profile)


if __name__ == "__main__":
    unittest.main()
