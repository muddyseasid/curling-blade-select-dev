"""Data contracts and exceptions for SQLite WAL rink generation persistence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from curling_blade_select.sheet_shard_fold.contracts import RankingWeights


class GenerationConflictError(RuntimeError):
    """Raised when optimistic generation lock does not match active ledger generation."""


class BatchConflictError(RuntimeError):
    """Raised when a batch_key is reused with a different canonical payload digest."""


@dataclass(frozen=True)
class GenerationRecord:
    """Persisted grooming generation checkpoint stored in rink_generations."""

    generation: int
    parent_generation: int
    weights: RankingWeights
    weights_digest: str
    fold_digest: str
    created_ts: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize generation record to a JSON-compatible dictionary."""
        return {
            "generation": self.generation,
            "parent_generation": self.parent_generation,
            "weights": self.weights.to_dict(),
            "weights_digest": self.weights_digest,
            "fold_digest": self.fold_digest,
            "created_ts": self.created_ts,
        }


@dataclass(frozen=True)
class CommitRecord:
    """Persisted batch selection commit entry stored in blade_rank_commits."""

    batch_key: str
    payload_digest: str
    generation: int
    candidate_count: int
    top_k_items: tuple[dict[str, Any], ...]
    fold_digest: str
    status: str
    committed_ts: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize commit record for API inspection."""
        return {
            "batch_key": self.batch_key,
            "payload_digest": self.payload_digest,
            "generation": self.generation,
            "candidate_count": self.candidate_count,
            "top_k_items": list(self.top_k_items),
            "fold_digest": self.fold_digest,
            "status": self.status,
            "committed_ts": self.committed_ts,
        }


@dataclass(frozen=True)
class CommitResult:
    """Result of committing a batch under optimistic WAL locking."""

    commit: CommitRecord
    generation_record: GenerationRecord
    idempotent_replay: bool


@dataclass(frozen=True)
class RollbackReceipt:
    """Summary returned after atomically rolling back the ledger to a prior generation."""

    from_generation: int
    to_generation: int
    reverted_commits: int
    reverted_withdrawals: int
    restored_weights: RankingWeights

    def to_dict(self) -> dict[str, Any]:
        """Serialize rollback receipt."""
        return {
            "from_generation": self.from_generation,
            "to_generation": self.to_generation,
            "reverted_commits": self.reverted_commits,
            "reverted_withdrawals": self.reverted_withdrawals,
            "restored_weights": self.restored_weights.to_dict(),
        }
