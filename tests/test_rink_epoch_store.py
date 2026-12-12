"""Unit tests for rink_epoch_store SQLite WAL ledger, idempotency, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from curling_blade_select.rink_epoch_store import (
    BatchConflictError,
    GenerationConflictError,
    RinkEpochStore,
    compute_payload_digest,
)
from curling_blade_select.sheet_shard_fold.contracts import (
    RankedBladeChoice,
    RankingWeights,
)


def _sample_choice() -> list[RankedBladeChoice]:
    return [
        RankedBladeChoice(
            rank=1,
            rink_sheet="sheet_a",
            blade_sku="iceking_42_hrc60",
            pass_seq=1,
            score_micro=42000000000,
            score=0.42,
            sheet_weight=0.5,
        )
    ]


class TestRinkEpochStore(unittest.TestCase):
    """Tests SQLite WAL mode, optimistic locking, idempotent replay, withdrawal, rollback."""

    def test_file_backed_store_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "rink_ledger.db")
            store = RinkEpochStore(db_path=db_file)
            try:
                self.assertEqual(store.journal_mode(), "wal")
                self.assertEqual(store.current_generation(), 0)
            finally:
                store.close()

    def test_idempotent_batch_key_replay_does_not_advance_generation(self) -> None:
        store = RinkEpochStore(db_path=":memory:")
        try:
            digest = compute_payload_digest({"batch": "b1", "count": 4})
            w1 = RankingWeights(0.30, 0.20, 0.30, 0.20)
            first = store.commit_batch(
                batch_key="batch_01",
                payload_digest=digest,
                expected_generation=0,
                weights=w1,
                fold_digest="fold_a",
                candidate_count=4,
                top_k_choices=_sample_choice(),
            )
            replay = store.commit_batch(
                batch_key="batch_01",
                payload_digest=digest,
                expected_generation=0,
                weights=w1,
                fold_digest="fold_a",
                candidate_count=4,
                top_k_choices=_sample_choice(),
            )
            self.assertFalse(first.idempotent_replay)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.commit.generation, 1)
            self.assertEqual(store.current_generation(), 1)
        finally:
            store.close()

    def test_batch_key_with_conflicting_payload_raises_error(self) -> None:
        store = RinkEpochStore(db_path=":memory:")
        try:
            store.commit_batch(
                batch_key="batch_01",
                payload_digest=compute_payload_digest({"v": 1}),
                expected_generation=0,
                weights=RankingWeights(),
                fold_digest="fold_1",
                candidate_count=3,
                top_k_choices=_sample_choice(),
            )
            with self.assertRaises(BatchConflictError):
                store.commit_batch(
                    batch_key="batch_01",
                    payload_digest=compute_payload_digest({"v": 2}),
                    expected_generation=1,
                    weights=RankingWeights(),
                    fold_digest="fold_2",
                    candidate_count=3,
                    top_k_choices=_sample_choice(),
                )
        finally:
            store.close()

    def test_optimistic_generation_lock_rejects_stale_expected_generation(self) -> None:
        store = RinkEpochStore(db_path=":memory:")
        try:
            store.commit_batch(
                batch_key="b1",
                payload_digest="d1",
                expected_generation=0,
                weights=RankingWeights(),
                fold_digest="f1",
                candidate_count=2,
                top_k_choices=_sample_choice(),
            )
            with self.assertRaises(GenerationConflictError):
                store.commit_batch(
                    batch_key="b2",
                    payload_digest="d2",
                    expected_generation=0,
                    weights=RankingWeights(),
                    fold_digest="f2",
                    candidate_count=2,
                    top_k_choices=_sample_choice(),
                )
        finally:
            store.close()

    def test_late_blade_withdrawal_and_reversion_on_rollback(self) -> None:
        store = RinkEpochStore(db_path=":memory:")
        try:
            w1 = RankingWeights(0.25, 0.25, 0.30, 0.20)
            w2 = RankingWeights(0.32, 0.18, 0.28, 0.22)
            store.commit_batch("b1", "d1", 0, w1, "f1", 4, _sample_choice())
            store.record_withdrawal("b1", [("sheet_a", "sku_1", 1)], expected_generation=1)
            store.commit_batch("b2", "d2", 1, w2, "f2", 4, _sample_choice())
            store.record_withdrawal("b2", [("sheet_b", "sku_2", 2)], expected_generation=2)
            self.assertEqual(len(store.list_withdrawn_keys()), 2)

            receipt = store.rollback_to_generation(1)
            self.assertEqual(receipt.from_generation, 2)
            self.assertEqual(receipt.to_generation, 1)
            self.assertEqual(receipt.reverted_commits, 1)
            self.assertEqual(receipt.reverted_withdrawals, 1)
            self.assertEqual(receipt.restored_weights, w1)
            self.assertEqual(store.list_withdrawn_keys(), (("sheet_a", "sku_1", 1),))
        finally:
            store.close()

    def test_rollback_allows_fresh_generation_commit_without_key_collision(self) -> None:
        store = RinkEpochStore(db_path=":memory:")
        try:
            w1 = RankingWeights(0.26, 0.24, 0.30, 0.20)
            w2 = RankingWeights(0.31, 0.19, 0.29, 0.21)
            store.commit_batch("b1", "d1", 0, w1, "f1", 4, _sample_choice())
            store.commit_batch("b2", "d2", 1, w2, "f2", 4, _sample_choice())
            store.rollback_to_generation(1)

            res = store.commit_batch("b3", "d3", 1, w2, "f3", 5, _sample_choice())
            self.assertEqual(res.commit.generation, 2)
            self.assertEqual(store.current_generation(), 2)
            active_keys = [c.batch_key for c in store.list_commits(include_rolled_back=False)]
            self.assertEqual(active_keys, ["b1", "b3"])
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
