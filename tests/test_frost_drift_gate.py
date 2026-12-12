"""Unit tests for frost_drift_gate exponential sheet weighting and quarantine."""

from __future__ import annotations

import math
import unittest

from curling_blade_select.frost_drift_gate import (
    FrostDriftGate,
    FrostGateConfig,
    StaleVersionError,
    compute_safe_sheet_weights,
)
from curling_blade_select.pebble_drag_norm.contracts import NormalizedBlade
from curling_blade_select.sheet_shard_fold import RankingWeights, SheetShardFolder


def _make_fold(sheet_specs: list[tuple[str, float, float]]) -> object:
    blades = []
    for idx, (sheet, humidity, frost) in enumerate(sheet_specs, start=1):
        blades.append(
            NormalizedBlade(
                rink_sheet=sheet,
                blade_sku=f"sku_{idx}",
                pass_seq=idx,
                shard_id=idx % 4,
                bevel_z=0.4,
                hardness_z=0.3,
                pebble_drag_z=0.5,
                curl_swing_z=0.2,
                raw_drag_coeff=9.1,
                raw_curl_swing=9.3,
                humidity_pct=humidity,
                frost_index=frost,
                measured_ts=1700000000 + idx,
            )
        )
    return SheetShardFolder().fold_batch(blades, weights=RankingWeights(), generation=0)


class TestFrostDriftGate(unittest.TestCase):
    """Tests extreme-logit safe weighting, frosted-sheet quarantine, and version fencing."""

    def test_extreme_positive_and_negative_logits_prevent_overflow_and_underflow(self) -> None:
        high_weights = compute_safe_sheet_weights({"sheet_a": 1400.0, "sheet_b": 1399.0})
        self.assertTrue(all(math.isfinite(w) for w in high_weights.values()))
        self.assertAlmostEqual(sum(high_weights.values()), 1.0, places=10)
        self.assertGreater(high_weights["sheet_a"], high_weights["sheet_b"])

        low_weights = compute_safe_sheet_weights({"sheet_a": -1400.0, "sheet_b": -1402.0})
        self.assertTrue(all(math.isfinite(w) for w in low_weights.values()))
        self.assertAlmostEqual(sum(low_weights.values()), 1.0, places=10)
        self.assertGreater(low_weights["sheet_a"], low_weights["sheet_b"])

    def test_quarantines_frosted_outlier_sheet_and_zeros_its_weight(self) -> None:
        fold = _make_fold(
            [
                ("sheet_a", 45.0, 0.7),
                ("sheet_b", 46.0, 0.8),
                ("sheet_c", 45.5, 0.75),
                ("sheet_d", 48.0, 5.2),
            ]
        )
        gate = FrostDriftGate(FrostGateConfig(max_frost_index=3.5))
        report = gate.evaluate_fold(fold, grooming_version=0)
        self.assertEqual(report.quarantined_sheets, ("sheet_d",))
        self.assertTrue(report.drift_alert)
        self.assertNotIn("sheet_d", report.active_weights)
        self.assertAlmostEqual(sum(report.active_weights.values()), 1.0, places=10)

    def test_quarantines_sheet_with_excessive_humidity_drift(self) -> None:
        fold = _make_fold(
            [
                ("sheet_a", 45.0, 0.6),
                ("sheet_b", 46.0, 0.7),
                ("sheet_c", 72.0, 0.8),
            ]
        )
        gate = FrostDriftGate(FrostGateConfig(max_humidity_drift=18.0, baseline_humidity_pct=45.0))
        report = gate.evaluate_fold(fold, grooming_version=0)
        self.assertEqual(report.quarantined_sheets, ("sheet_c",))
        metric_c = [m for m in report.sheet_metrics if m.rink_sheet == "sheet_c"][0]
        self.assertEqual(metric_c.quarantine_reason, "humidity_drift_exceeded")

    def test_grooming_version_fence_rejects_stale_evaluation(self) -> None:
        fold = _make_fold([("sheet_a", 45.0, 0.6), ("sheet_b", 46.0, 0.7)])
        gate = FrostDriftGate()
        gate.evaluate_fold(fold, grooming_version=1)
        with self.assertRaises(StaleVersionError):
            gate.evaluate_fold(fold, grooming_version=0)

    def test_rollback_restores_humidity_baseline_and_clears_future_quarantine(self) -> None:
        clean_fold = _make_fold([("sheet_a", 45.0, 0.6), ("sheet_b", 46.0, 0.7)])
        drift_fold = _make_fold([("sheet_a", 58.0, 0.7), ("sheet_b", 59.0, 4.9)])
        gate = FrostDriftGate()
        rep_1 = gate.evaluate_fold(clean_fold, grooming_version=1)
        gate.evaluate_fold(drift_fold, grooming_version=2)
        self.assertEqual(gate.quarantined_sheets, ("sheet_b",))

        dropped = gate.rollback_to_generation(1)
        self.assertEqual(dropped, 1)
        self.assertEqual(gate.active_version, 1)
        self.assertEqual(gate.quarantined_sheets, ())
        self.assertAlmostEqual(gate.baseline_humidity_pct, rep_1.baseline_humidity_pct, places=6)

    def test_empty_fold_returns_safe_empty_weights(self) -> None:
        empty_fold = SheetShardFolder().fold_batch([], weights=RankingWeights(), generation=0)
        gate = FrostDriftGate()
        report = gate.evaluate_fold(empty_fold, grooming_version=0)
        self.assertEqual(report.active_weights, {})
        self.assertEqual(report.quarantined_sheets, ())
        self.assertFalse(report.drift_alert)


if __name__ == "__main__":
    unittest.main()
