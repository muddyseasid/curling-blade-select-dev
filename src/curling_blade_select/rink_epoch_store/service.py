"""SQLite WAL ledger with BEGIN IMMEDIATE optimistic locking, idempotency, and rollback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from typing import Any, Sequence

from curling_blade_select.rink_epoch_store.contracts import (
    BatchConflictError,
    CommitRecord,
    CommitResult,
    GenerationConflictError,
    GenerationRecord,
    RollbackReceipt,
)
from curling_blade_select.sheet_shard_fold.contracts import (
    RankedBladeChoice,
    RankingWeights,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS rink_generations ("
    "generation INTEGER PRIMARY KEY, parent_generation INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, weights_digest TEXT NOT NULL, "
    "fold_digest TEXT NOT NULL, created_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS blade_rank_commits ("
    "batch_key TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, "
    "generation INTEGER NOT NULL, candidate_count INTEGER NOT NULL, "
    "top_k_json TEXT NOT NULL, fold_digest TEXT NOT NULL, "
    "status TEXT NOT NULL, committed_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS withdrawn_blades ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, "
    "rink_sheet TEXT NOT NULL, blade_sku TEXT NOT NULL, pass_seq INTEGER NOT NULL, "
    "generation INTEGER NOT NULL, reason TEXT NOT NULL, withdrawn_ts INTEGER NOT NULL, "
    "UNIQUE(rink_sheet, blade_sku, pass_seq, generation))",
    "CREATE TABLE IF NOT EXISTS batch_blade_inputs ("
    "batch_key TEXT PRIMARY KEY, accepted_json TEXT NOT NULL, "
    "top_k INTEGER NOT NULL, flood_cutoff_ts INTEGER)",
    "CREATE TABLE IF NOT EXISTS batch_response_snapshots ("
    "batch_key TEXT PRIMARY KEY, generation INTEGER NOT NULL, "
    "idempotent_replay INTEGER NOT NULL, intake_json TEXT NOT NULL, "
    "weights_digest TEXT NOT NULL, frost_gate_json TEXT NOT NULL)",
)


def compute_payload_digest(payload: Any) -> str:
    """Compute canonical SHA-256 digest of a JSON-serializable batch payload."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_encoded_payload_digest(encoded_payload: str | bytes) -> str:
    """Compute SHA-256 over an already canonicalized (sorted, compact) JSON encoding."""
    if isinstance(encoded_payload, str):
        encoded_payload = encoded_payload.encode("utf-8")
    return hashlib.sha256(encoded_payload).hexdigest()


class RinkEpochStore:
    """Thread-safe SQLite WAL ledger managing grooming generations and blade withdrawals."""

    def __init__(
        self,
        db_path: str = ":memory:",
        initial_weights: RankingWeights | None = None,
        busy_timeout_ms: int = 5000,
    ) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            db_path,
            timeout=busy_timeout_ms / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema(initial_weights or RankingWeights())

    def _init_schema(self, initial_weights: RankingWeights) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in _SCHEMA_SQL:
                    self._conn.execute(stmt)
                if self._conn.execute("SELECT COUNT(*) FROM rink_generations").fetchone()[0] == 0:
                    w_dict = initial_weights.to_dict()
                    self._conn.execute(
                        "INSERT INTO rink_generations VALUES (?, ?, ?, ?, ?, ?)",
                        (0, 0, json.dumps(w_dict, sort_keys=True), compute_payload_digest(w_dict), "genesis", int(time.time())),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        """Return active SQLite journal_mode pragma string."""
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else ""

    def current_generation(self) -> int:
        """Return highest active generation number in rink_generations."""
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(generation), 0) FROM rink_generations").fetchone()
            return int(row[0])

    @staticmethod
    def _row_to_gen(row: sqlite3.Row) -> GenerationRecord:
        return GenerationRecord(
            generation=int(row["generation"]),
            parent_generation=int(row["parent_generation"]),
            weights=RankingWeights.from_dict(json.loads(row["weights_json"])),
            weights_digest=str(row["weights_digest"]),
            fold_digest=str(row["fold_digest"]),
            created_ts=int(row["created_ts"]),
        )

    @staticmethod
    def _row_to_commit(row: sqlite3.Row) -> CommitRecord:
        return CommitRecord(
            batch_key=str(row["batch_key"]),
            payload_digest=str(row["payload_digest"]),
            generation=int(row["generation"]),
            candidate_count=int(row["candidate_count"]),
            top_k_items=tuple(json.loads(row["top_k_json"])),
            fold_digest=str(row["fold_digest"]),
            status=str(row["status"]),
            committed_ts=int(row["committed_ts"]),
        )

    def get_generation(self, generation: int) -> GenerationRecord | None:
        """Load a persisted GenerationRecord by generation number."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM rink_generations WHERE generation = ?", (generation,)).fetchone()
            return self._row_to_gen(row) if row is not None else None

    def list_commits(self, include_rolled_back: bool = False) -> tuple[CommitRecord, ...]:
        """List committed batches ordered by generation ascending."""
        sql = "SELECT * FROM blade_rank_commits"
        if not include_rolled_back:
            sql += " WHERE status = 'committed'"
        sql += " ORDER BY generation ASC, batch_key ASC"
        with self._lock:
            return tuple(self._row_to_commit(r) for r in self._conn.execute(sql).fetchall())

    def commit_batch(
        self,
        batch_key: str,
        payload_digest: str,
        expected_generation: int,
        weights: RankingWeights,
        fold_digest: str,
        candidate_count: int,
        top_k_choices: Sequence[RankedBladeChoice],
        replay_artifacts: dict[str, Any] | None = None,
        enforce_replay_fence: bool = False,
    ) -> CommitResult:
        """Persist a ranked batch atomically with optimistic generation lock and idempotency.

        When ``replay_artifacts`` is supplied, replay inputs and the slim response snapshot
        are written inside the same ``BEGIN IMMEDIATE`` transaction, keeping the hot-path
        transaction count unchanged. Idempotent replays are fence-exempt by default (they
        are pure reads of a historical commit); pass ``enforce_replay_fence`` to also
        require ``expected_generation`` to match the current generation on replay.
        """
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM blade_rank_commits WHERE batch_key = ?", (batch_key,)
                ).fetchone()
                if existing is not None and str(existing["status"]) == "committed":
                    if str(existing["payload_digest"]) != payload_digest:
                        raise BatchConflictError(f"Batch key {batch_key!r} payload conflict")
                    if enforce_replay_fence:
                        cur_gen_replay = int(
                            self._conn.execute(
                                "SELECT COALESCE(MAX(generation), 0) FROM rink_generations"
                            ).fetchone()[0]
                        )
                        if expected_generation != cur_gen_replay:
                            raise GenerationConflictError(
                                f"Expected generation {expected_generation}, found {cur_gen_replay}"
                            )
                    c_rec = self._row_to_commit(existing)
                    g_row = self._conn.execute(
                        "SELECT * FROM rink_generations WHERE generation = ?", (c_rec.generation,)
                    ).fetchone()
                    self._conn.execute("COMMIT")
                    return CommitResult(c_rec, self._row_to_gen(g_row), idempotent_replay=True)

                cur_gen = int(self._conn.execute("SELECT COALESCE(MAX(generation), 0) FROM rink_generations").fetchone()[0])
                if expected_generation != cur_gen:
                    raise GenerationConflictError(f"Expected generation {expected_generation}, found {cur_gen}")

                next_gen = cur_gen + 1
                now_ts = int(time.time())
                w_dict = weights.to_dict()
                w_json, w_digest = json.dumps(w_dict, sort_keys=True), compute_payload_digest(w_dict)
                top_list = [item.to_dict() for item in top_k_choices]
                top_json = json.dumps(top_list, sort_keys=True)

                self._conn.execute(
                    "INSERT INTO rink_generations VALUES (?, ?, ?, ?, ?, ?)",
                    (next_gen, cur_gen, w_json, w_digest, fold_digest, now_ts),
                )
                if existing is not None:
                    self._conn.execute(
                        "UPDATE blade_rank_commits SET payload_digest=?, generation=?, candidate_count=?, "
                        "top_k_json=?, fold_digest=?, status='committed', committed_ts=? WHERE batch_key=?",
                        (payload_digest, next_gen, candidate_count, top_json, fold_digest, now_ts, batch_key),
                    )
                else:
                    self._conn.execute(
                        "INSERT INTO blade_rank_commits VALUES (?, ?, ?, ?, ?, ?, 'committed', ?)",
                        (batch_key, payload_digest, next_gen, candidate_count, top_json, fold_digest, now_ts),
                    )
                if replay_artifacts is not None:
                    cutoff = replay_artifacts["flood_cutoff_ts"]
                    self._conn.execute(
                        "INSERT OR REPLACE INTO batch_blade_inputs "
                        "(batch_key, accepted_json, top_k, flood_cutoff_ts) VALUES (?, ?, ?, ?)",
                        (
                            batch_key,
                            replay_artifacts["accepted_json"],
                            int(replay_artifacts["top_k"]),
                            None if cutoff is None else int(cutoff),
                        ),
                    )
                    self._conn.execute(
                        "INSERT OR REPLACE INTO batch_response_snapshots "
                        "(batch_key, generation, idempotent_replay, intake_json, weights_digest, frost_gate_json) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            batch_key,
                            next_gen,
                            0,
                            json.dumps(replay_artifacts["intake"], sort_keys=True, separators=(",", ":")),
                            str(replay_artifacts["weights_digest"]),
                            json.dumps(replay_artifacts["frost_gate"], sort_keys=True, separators=(",", ":")),
                        ),
                    )
                self._conn.execute("COMMIT")
                return CommitResult(
                    CommitRecord(batch_key, payload_digest, next_gen, candidate_count, tuple(top_list), fold_digest, "committed", now_ts),
                    GenerationRecord(next_gen, cur_gen, weights, w_digest, fold_digest, now_ts),
                    idempotent_replay=False,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_withdrawal(
        self,
        batch_key: str,
        withdrawn_keys: Sequence[tuple[str, str, int]],
        expected_generation: int,
        reason: str = "late_blade_retraction",
    ) -> int:
        """Persist late-blade withdrawal tombstones inside BEGIN IMMEDIATE transaction."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur_gen = int(self._conn.execute("SELECT COALESCE(MAX(generation), 0) FROM rink_generations").fetchone()[0])
                if expected_generation != cur_gen:
                    raise GenerationConflictError(f"Expected generation {expected_generation}, found {cur_gen}")
                now_ts, inserted = int(time.time()), 0
                for sheet, sku, pass_seq in sorted(set(withdrawn_keys)):
                    cur = self._conn.execute(
                        "INSERT OR IGNORE INTO withdrawn_blades "
                        "(batch_key, rink_sheet, blade_sku, pass_seq, generation, reason, withdrawn_ts) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (batch_key, sheet, sku, int(pass_seq), cur_gen, reason, now_ts),
                    )
                    inserted += cur.rowcount
                self._conn.execute("COMMIT")
                return inserted
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_withdrawn_keys(self, max_generation: int | None = None) -> tuple[tuple[str, str, int], ...]:
        """Return active withdrawn canonical blade keys sorted deterministically."""
        with self._lock:
            if max_generation is None:
                rows = self._conn.execute(
                    "SELECT DISTINCT rink_sheet, blade_sku, pass_seq FROM withdrawn_blades "
                    "ORDER BY rink_sheet ASC, blade_sku ASC, pass_seq ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT DISTINCT rink_sheet, blade_sku, pass_seq FROM withdrawn_blades "
                    "WHERE generation <= ? ORDER BY rink_sheet ASC, blade_sku ASC, pass_seq ASC",
                    (max_generation,),
                ).fetchall()
            return tuple((str(r["rink_sheet"]), str(r["blade_sku"]), int(r["pass_seq"])) for r in rows)

    def get_batch_inputs(self, batch_key: str) -> dict[str, Any] | None:
        """Load persisted sanitized batch inputs used to replay a committed selection."""
        with self._lock:
            row = self._conn.execute(
                "SELECT accepted_json, top_k, flood_cutoff_ts FROM batch_blade_inputs WHERE batch_key = ?",
                (batch_key,),
            ).fetchone()
        if row is None:
            return None
        accepted = json.loads(str(row["accepted_json"]))
        return {
            "accepted": tuple(accepted),
            "top_k": int(row["top_k"]),
            "flood_cutoff_ts": None if row["flood_cutoff_ts"] is None else int(row["flood_cutoff_ts"]),
        }

    def save_response_snapshot(
        self,
        batch_key: str,
        generation: int,
        idempotent_replay: bool,
        response: dict[str, Any],
    ) -> None:
        """Persist first-issue response fields not already held by normalized ledger tables.

        Top-K, fold digest, and weights live in ``blade_rank_commits`` /
        ``rink_generations`` and are re-joined on replay, so no large blobs are
        duplicated here.
        """
        slim = {
            "intake": response["intake"],
            "weights_digest": response["weights_digest"],
            "frost_gate": response["frost_gate"],
        }
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT OR REPLACE INTO batch_response_snapshots "
                    "(batch_key, generation, idempotent_replay, intake_json, weights_digest, frost_gate_json) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        batch_key,
                        int(generation),
                        1 if idempotent_replay else 0,
                        json.dumps(slim["intake"], sort_keys=True, separators=(",", ":")),
                        str(slim["weights_digest"]),
                        json.dumps(slim["frost_gate"], sort_keys=True, separators=(",", ":")),
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_response_snapshot(self, batch_key: str) -> dict[str, Any] | None:
        """Load the slim first-issue snapshot; full response is materialized by the pipeline."""
        with self._lock:
            row = self._conn.execute(
                "SELECT generation, idempotent_replay, intake_json, weights_digest, frost_gate_json "
                "FROM batch_response_snapshots WHERE batch_key = ?",
                (batch_key,),
            ).fetchone()
        if row is None:
            return None
        return {
            "generation": int(row["generation"]),
            "idempotent_replay": bool(row["idempotent_replay"]),
            "intake": json.loads(str(row["intake_json"])),
            "weights_digest": str(row["weights_digest"]),
            "frost_gate": json.loads(str(row["frost_gate_json"])),
        }

    def amend_committed_batch(
        self,
        batch_key: str,
        weights: RankingWeights,
        fold_digest: str,
        candidate_count: int,
        top_k_choices: Sequence[RankedBladeChoice],
        generation: int,
    ) -> CommitRecord:
        """Amend an existing committed batch in place after blade withdrawal without advancing generations."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM blade_rank_commits WHERE batch_key = ?", (batch_key,)
                ).fetchone()
                if existing is None:
                    raise KeyError(f"Committed batch {batch_key!r} not found")
                now_ts = int(time.time())
                w_dict = weights.to_dict()
                w_json, w_digest = json.dumps(w_dict, sort_keys=True), compute_payload_digest(w_dict)
                top_json = json.dumps([item.to_dict() for item in top_k_choices], sort_keys=True)
                self._conn.execute(
                    "UPDATE blade_rank_commits SET candidate_count=?, top_k_json=?, fold_digest=?, "
                    "committed_ts=? WHERE batch_key=?",
                    (candidate_count, top_json, fold_digest, now_ts, batch_key),
                )
                self._conn.execute(
                    "UPDATE rink_generations SET weights_json=?, weights_digest=?, fold_digest=? "
                    "WHERE generation=?",
                    (w_json, w_digest, fold_digest, generation),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        refreshed = self._row_to_commit(
            self._conn.execute(
                "SELECT * FROM blade_rank_commits WHERE batch_key = ?", (batch_key,)
            ).fetchone()
        )
        return refreshed

    def rollback_to_generation(self, target_generation: int) -> RollbackReceipt:
        """Atomically revert ledger generations, commits, and withdrawals after target."""
        if target_generation < 0:
            raise ValueError("target_generation must be non-negative")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                from_gen = int(self._conn.execute("SELECT COALESCE(MAX(generation), 0) FROM rink_generations").fetchone()[0])
                if target_generation > from_gen:
                    raise GenerationConflictError(f"Target generation {target_generation} exceeds {from_gen}")
                target_row = self._conn.execute(
                    "SELECT * FROM rink_generations WHERE generation = ?", (target_generation,)
                ).fetchone()
                if target_row is None:
                    raise GenerationConflictError(f"Generation {target_generation} not found")

                rev_commits = self._conn.execute(
                    "UPDATE blade_rank_commits SET status='rolled_back' "
                    "WHERE generation > ? AND status='committed'",
                    (target_generation,),
                ).rowcount
                rev_withdrawals = self._conn.execute(
                    "DELETE FROM withdrawn_blades WHERE generation > ?", (target_generation,)
                ).rowcount
                # Drop replay inputs/snapshots tied to reverted generations so a re-commit
                # after rollback starts from a clean first-issue record.
                self._conn.execute(
                    "DELETE FROM batch_response_snapshots WHERE generation > ?",
                    (target_generation,),
                )
                self._conn.execute(
                    "DELETE FROM batch_blade_inputs WHERE batch_key IN ("
                    "SELECT batch_key FROM blade_rank_commits WHERE generation > ?)",
                    (target_generation,),
                )
                self._conn.execute("DELETE FROM rink_generations WHERE generation > ?", (target_generation,))
                restored = RankingWeights.from_dict(json.loads(target_row["weights_json"]))
                self._conn.execute("COMMIT")
                return RollbackReceipt(from_gen, target_generation, rev_commits, rev_withdrawals, restored)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
