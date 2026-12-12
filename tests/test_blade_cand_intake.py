"""Unit tests for blade_cand_intake sanitization, causal cutoff, and sharding."""

from __future__ import annotations

import math
import unittest

from curling_blade_select.blade_cand_intake import (
    BladeCandidateIntakeService,
    IntakeConfig,
    compute_shard_id,
)


def _sample_record(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "rink_sheet": "sheet_a",
        "blade_sku": "iceking_42_hrc60",
        "pass_seq": 1,
        "bevel_angle_deg": 36.0,
        "steel_hardness_hrc": 60.0,
        "ice_temp_c": -4.2,
        "pebble_mm": 1.9,
        "hog_time_s": 14.8,
        "measured_ts": 1700000100,
        "humidity_pct": 46.0,
        "frost_index": 0.7,
        "is_padding": False,
        "blade_condition": "ready",
    }
    base.update(overrides)
    return base


class TestBladeCandIntake(unittest.TestCase):
    """Tests candidate telemetry filtering, masking, causal cutoff, and sharding."""

    def test_masks_padding_and_nicked_blades(self) -> None:
        svc = BladeCandidateIntakeService()
        rows = [
            _sample_record(pass_seq=1),
            _sample_record(pass_seq=2, is_padding=True, bevel_angle_deg=999.0),
            _sample_record(pass_seq=3, blade_condition="nicked", hog_time_s=float("inf")),
            _sample_record(pass_seq=4, blade_condition="warped"),
        ]
        report = svc.ingest(rows)
        self.assertEqual(len(report.accepted), 1)
        self.assertEqual(report.accepted[0].pass_seq, 1)
        self.assertEqual(report.masked_count, 3)

    def test_rejects_non_finite_and_out_of_range_sentinels(self) -> None:
        svc = BladeCandidateIntakeService()
        rows = [
            _sample_record(pass_seq=1),
            _sample_record(pass_seq=2, bevel_angle_deg=float("nan")),
            _sample_record(pass_seq=3, hog_time_s=float("inf")),
            _sample_record(pass_seq=4, ice_temp_c=-99.0),
            _sample_record(pass_seq=5, pebble_mm=-1.0),
        ]
        report = svc.ingest(rows)
        self.assertEqual(len(report.accepted), 1)
        self.assertEqual(report.non_finite_count, 2)
        self.assertEqual(report.out_of_range_count, 2)
        self.assertTrue(all(math.isfinite(c.bevel_angle_deg) for c in report.accepted))

    def test_enforces_causal_flood_session_cutoff(self) -> None:
        svc = BladeCandidateIntakeService()
        rows = [
            _sample_record(pass_seq=1, measured_ts=1700000090),
            _sample_record(pass_seq=2, measured_ts=1700000100),
            _sample_record(pass_seq=3, measured_ts=1700000101),
            _sample_record(pass_seq=4, measured_ts=1700000500),
        ]
        report = svc.ingest(rows, flood_cutoff_ts=1700000100)
        self.assertEqual([c.pass_seq for c in report.accepted], [1, 2])
        self.assertEqual(report.causal_dropped_count, 2)

    def test_deterministic_sharding_and_permutation_invariance(self) -> None:
        svc = BladeCandidateIntakeService(IntakeConfig(num_shards=4))
        rows = [
            _sample_record(rink_sheet="sheet_c", blade_sku="nordic_38", pass_seq=2),
            _sample_record(rink_sheet="sheet_a", blade_sku="iceking_42", pass_seq=1),
            _sample_record(rink_sheet="sheet_b", blade_sku="kelvin_45", pass_seq=3),
        ]
        rep_fwd = svc.ingest(rows)
        rep_rev = svc.ingest(list(reversed(rows)))
        self.assertEqual(rep_fwd.accepted, rep_rev.accepted)
        for cand in rep_fwd.accepted:
            expected = compute_shard_id(cand.rink_sheet, cand.blade_sku, cand.pass_seq, 4)
            self.assertEqual(cand.shard_id, expected)

    def test_deduplicates_identical_canonical_keys_deterministically(self) -> None:
        svc = BladeCandidateIntakeService()
        dup_a = _sample_record(pass_seq=7, bevel_angle_deg=35.0, measured_ts=1700000100)
        dup_b = _sample_record(pass_seq=7, bevel_angle_deg=39.0, measured_ts=1700000120)
        rep_1 = svc.ingest([dup_a, dup_b])
        rep_2 = svc.ingest([dup_b, dup_a])
        self.assertEqual(rep_1.accepted, rep_2.accepted)
        self.assertEqual(rep_1.duplicate_dropped_count, 1)
        self.assertEqual(rep_1.accepted[0].bevel_angle_deg, 35.0)

    def test_padded_batch_helper_leaves_accepted_candidates_identical(self) -> None:
        svc = BladeCandidateIntakeService()
        clean = [_sample_record(pass_seq=i) for i in range(1, 6)]
        padded = svc.build_padded_records(clean, pad_multiple=4)
        rep_clean = svc.ingest(clean)
        rep_padded = svc.ingest(padded)
        self.assertEqual(rep_clean.accepted, rep_padded.accepted)
        self.assertGreater(rep_padded.masked_count, 0)
        shards = svc.partition_by_shard(rep_clean.accepted)
        self.assertEqual(sum(len(v) for v in shards.values()), 5)


if __name__ == "__main__":
    unittest.main()
