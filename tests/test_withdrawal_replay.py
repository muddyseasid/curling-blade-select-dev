"""Regression tests for late-blade withdrawal, never-received parity, and out-of-order replay.

Covers the invariants:
- withdrawing a blade yields a board, frost gate, and weights identical to a run that
  never received the blade (same-batch and late withdrawal);
- cross-generation out-of-order re-submission returns the exact first-issue response and
  never advances the generation;
- rollback retains tombstones so a withdrawn blade can never be re-selected;
- the recompute scope is the dependency closure of the affected batches, leaving
  unrelated batches and generation numbering untouched;
- the persistence layer stores replay inputs/snapshots and amends commits in place.
"""

from __future__ import annotations

import unittest

from curling_blade_select.blade_parity_bench.service import generate_curling_candidates
from curling_blade_select.pipeline import BladeSelectPipeline
from curling_blade_select.rink_epoch_store import RinkEpochStore
from curling_blade_select.sheet_shard_fold.contracts import RankingWeights


def _key(record: dict) -> tuple[str, str, int]:
    return (record["rink_sheet"], record["blade_sku"], record["pass_seq"])


def _board(response: dict) -> list[tuple[str, str, int]]:
    return [(item["rink_sheet"], item["blade_sku"], item["pass_seq"]) for item in response["top_k"]]


class TestWithdrawalAndReplayParity(unittest.TestCase):
    """End-to-end withdrawal/replay semantics through the selection entry point."""

    def setUp(self) -> None:
        self.cands = generate_curling_candidates(count=20, seed=1524)
        self.target = _key(self.cands[3])
        self.cands_minus = [c for c in self.cands if _key(c) != self.target]

    def test_same_batch_withdrawal_matches_never_received_world_exactly(self) -> None:
        pipe_never = BladeSelectPipeline(":memory:")
        never = pipe_never.select_batch("b1", self.cands_minus, top_k=5)
        try:
            pipe = BladeSelectPipeline(":memory:")
            withdrawn = pipe.select_batch("b1", self.cands, top_k=5, withdrawn_keys=[self.target])
            try:
                self.assertEqual(withdrawn["weights"], never["weights"])
                self.assertEqual(withdrawn["weights_digest"], never["weights_digest"])
                self.assertEqual(withdrawn["fold_digest"], never["fold_digest"])
                self.assertEqual(_board(withdrawn), _board(never))
                self.assertEqual(withdrawn["frost_gate"], never["frost_gate"])
                self.assertEqual(withdrawn["intake"], never["intake"])
            finally:
                pipe.close()
        finally:
            pipe_never.close()

    def test_late_withdrawal_rewrites_board_and_weights_to_never_received(self) -> None:
        pipe = BladeSelectPipeline(":memory:")
        first = pipe.select_batch("b1", self.cands, top_k=5)
        on_board = next(key for key in _board(first) if key in {_key(c) for c in self.cands})
        reduced = [c for c in self.cands if _key(c) != on_board]
        ref_pipe = BladeSelectPipeline(":memory:")
        reference = ref_pipe.select_batch("b1", reduced, top_k=5)
        try:
            receipt = pipe.withdraw_blades("b1", [on_board])
            state = pipe.inspect_state()
            self.assertEqual(state["weights"], reference["weights"])
            self.assertEqual(receipt["active_fold_digest"], reference["fold_digest"])
            committed_board = {
                (item["rink_sheet"], item["blade_sku"], item["pass_seq"])
                for item in state["commits"][0]["top_k_items"]
            }
            self.assertNotIn(on_board, committed_board)
            self.assertIn(on_board, set(pipe.store.list_withdrawn_keys()))
            # Re-submitting the old batch after withdrawal returns the corrected board.
            replay = pipe.select_batch("b1", self.cands, top_k=5)
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["fold_digest"], reference["fold_digest"])
            self.assertEqual(_board(replay), _board(reference))
        finally:
            ref_pipe.close()
            pipe.close()

    def test_out_of_order_replay_returns_first_issue_snapshot_without_advancing_generation(self) -> None:
        pipe = BladeSelectPipeline(":memory:")
        try:
            first = pipe.select_batch("x1", self.cands, top_k=5)
            pipe.select_batch("x2", generate_curling_candidates(count=12, seed=51), top_k=4)
            self.assertEqual(pipe.store.current_generation(), 2)
            replay = pipe.select_batch("x1", self.cands, top_k=5)
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["generation"], first["generation"])
            self.assertEqual(replay["fold_digest"], first["fold_digest"])
            self.assertEqual(replay["weights"], first["weights"])
            self.assertEqual(replay["weights_digest"], first["weights_digest"])
            self.assertEqual(replay["frost_gate"], first["frost_gate"])
            self.assertEqual(_board(replay), _board(first))
            self.assertEqual(set(replay.keys()), set(first.keys()))
            # A pure read replay must not create a generation.
            self.assertEqual(pipe.store.current_generation(), 2)
            # A changed payload under the same batch key is still a conflict.
            with self.assertRaises(Exception) as ctx:
                pipe.select_batch("x1", self.cands[:5], top_k=5)
            self.assertEqual(type(ctx.exception).__name__, "BatchConflictError")
        finally:
            pipe.close()

    def test_replay_respects_explicit_generation_fence_but_defaults_to_fence_exempt(self) -> None:
        from curling_blade_select.rink_epoch_store.contracts import GenerationConflictError

        pipe = BladeSelectPipeline(":memory:")
        try:
            pipe.select_batch("k1", self.cands, top_k=3)
            pipe.select_batch("k2", generate_curling_candidates(count=10, seed=4), top_k=3)
            self.assertEqual(pipe.store.current_generation(), 2)
            # Default replay (no explicit fence) stays a pure historical read.
            self.assertTrue(pipe.select_batch("k1", self.cands, top_k=3)["idempotent_replay"])
            self.assertTrue(
                pipe.select_batch("k1", self.cands, top_k=3, expected_generation=2)[
                    "idempotent_replay"
                ]
            )
            # An explicit stale fence is rejected.
            with self.assertRaises(GenerationConflictError):
                pipe.select_batch("k1", self.cands, top_k=3, expected_generation=0)
        finally:
            pipe.close()

    def test_rollback_keeps_tombstone_and_never_reselects_withdrawn_blade(self) -> None:
        pipe = BladeSelectPipeline(":memory:")
        try:
            first = pipe.select_batch("b1", self.cands, top_k=5)
            on_board = next(key for key in _board(first) if key in {_key(c) for c in self.cands})
            pipe.withdraw_blades("b1", [on_board])
            pipe.select_batch("b2", generate_curling_candidates(count=16, seed=777), top_k=4)
            self.assertEqual(pipe.store.current_generation(), 2)

            pipe.rollback_generation(1)
            self.assertEqual(pipe.store.current_generation(), 1)
            # The generation-1 tombstone survives a rollback to generation 1.
            self.assertIn(on_board, set(pipe.store.list_withdrawn_keys()))

            after = pipe.select_batch("b3", self.cands, top_k=5)
            self.assertNotIn(on_board, _board(after))

            reference_pipe = BladeSelectPipeline(":memory:")
            try:
                reduced = [c for c in self.cands if _key(c) != on_board]
                reference_pipe.select_batch("b1", reduced, top_k=5)
                reference = reference_pipe.select_batch(
                    "b3", self.cands, top_k=5, withdrawn_keys=[on_board]
                )
                self.assertEqual(after["weights"], reference["weights"])
                self.assertEqual(after["fold_digest"], reference["fold_digest"])
                self.assertEqual(_board(after), _board(reference))
            finally:
                reference_pipe.close()
        finally:
            pipe.close()

    def test_withdrawal_recomputes_only_affected_batches_and_preserves_numbering(self) -> None:
        batch_a = generate_curling_candidates(count=12, seed=11)
        batch_b = generate_curling_candidates(count=12, seed=22)
        key_a = _key(batch_a[0])
        pipe = BladeSelectPipeline(":memory:")
        ref = BladeSelectPipeline(":memory:")
        try:
            pipe.select_batch("chain_a", batch_a, top_k=4)
            pipe.select_batch("chain_b", batch_b, top_k=4)
            a_minus = [c for c in batch_a if _key(c) != key_a]
            ref_a = ref.select_batch("chain_a", a_minus, top_k=4)
            ref_b = ref.select_batch("chain_b", batch_b, top_k=4, withdrawn_keys=[key_a])

            receipt = pipe.withdraw_blades("chain_a", [key_a])
            self.assertEqual(receipt["recompute_scope"]["affected_generations"], [1, 2])
            self.assertEqual(
                [item["batch_key"] for item in receipt["replayed_batches"]],
                ["chain_a", "chain_b"],
            )
            self.assertEqual(pipe.store.current_generation(), 2)
            self.assertEqual(pipe.store.list_commits()[0].fold_digest, ref_a["fold_digest"])
            self.assertEqual(pipe.store.get_generation(2).weights, RankingWeights(**ref_b["weights"]))
            self.assertEqual(pipe.inspect_state()["weights"], ref_b["weights"])

            # A key unique to the later batch limits the scope to that single generation.
            unique = dict(batch_b[0])
            unique["rink_sheet"] = "sheet_late_only"
            unique["blade_sku"] = "late_only_sku"
            unique["pass_seq"] = 4242
            batch_b2 = [unique] + batch_b[1:]
            pipe2 = BladeSelectPipeline(":memory:")
            try:
                pipe2.select_batch("ca", batch_a, top_k=4)
                pipe2.select_batch("cb", batch_b2, top_k=4)
                late_receipt = pipe2.withdraw_blades("cb", [_key(unique)])
                self.assertEqual(late_receipt["recompute_scope"]["affected_generations"], [2])
                self.assertEqual(
                    [item["batch_key"] for item in late_receipt["replayed_batches"]], ["cb"]
                )
                self.assertEqual(late_receipt["replay_fence_generation"], 1)
            finally:
                pipe2.close()
        finally:
            ref.close()
            pipe.close()


class TestStoreReplayArtifacts(unittest.TestCase):
    """Direct persistence guarantees for replay inputs, snapshots, and in-place amendment."""

    def test_commit_artifacts_round_trip_and_rollback_cleans_them(self) -> None:
        store = RinkEpochStore(":memory:")
        try:
            weights = RankingWeights(0.3, 0.2, 0.3, 0.2)
            accepted = [{"rink_sheet": "sheet_a", "blade_sku": "sku_1", "pass_seq": 1}]
            accepted_json = '[{"blade_sku":"sku_1","pass_seq":1,"rink_sheet":"sheet_a"}]'
            store.commit_batch(
                "b1",
                "digest-1",
                0,
                weights,
                "fold-1",
                1,
                [],
                replay_artifacts={
                    "accepted_json": accepted_json,
                    "top_k": 5,
                    "flood_cutoff_ts": None,
                    "intake": {"accepted_count": 1},
                    "weights_digest": "wd-1",
                    "frost_gate": {"quarantined_sheets": []},
                },
            )
            inputs = store.get_batch_inputs("b1")
            self.assertIsNotNone(inputs)
            self.assertEqual(inputs["accepted"], tuple(accepted))
            self.assertEqual(inputs["top_k"], 5)
            snapshot = store.get_response_snapshot("b1")
            self.assertEqual(snapshot["weights_digest"], "wd-1")
            self.assertEqual(snapshot["intake"], {"accepted_count": 1})

            store.rollback_to_generation(0)
            self.assertIsNone(store.get_batch_inputs("b1"))
            self.assertIsNone(store.get_response_snapshot("b1"))
        finally:
            store.close()

    def test_amend_committed_batch_updates_ledger_without_new_generation(self) -> None:
        store = RinkEpochStore(":memory:")
        try:
            store.commit_batch("b1", "d1", 0, RankingWeights(), "fold-1", 4, [])
            new_weights = RankingWeights(0.31, 0.19, 0.29, 0.21)
            amended = store.amend_committed_batch(
                "b1", new_weights, "fold-amended", 3, [], generation=1
            )
            self.assertEqual(amended.fold_digest, "fold-amended")
            self.assertEqual(amended.candidate_count, 3)
            self.assertEqual(store.current_generation(), 1)
            self.assertEqual(store.get_generation(1).weights, new_weights)
            with self.assertRaises(KeyError):
                store.amend_committed_batch("missing", new_weights, "x", 1, [], generation=1)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
