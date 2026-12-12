"""Data contracts for six-mode parity audit, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModeParitySnapshot:
    """Deterministic fingerprint recorded for one execution mode during parity audit."""

    mode: str
    accepted_count: int
    total_score_micro: int
    fold_digest: str
    weights_digest: str
    top_k_keys: tuple[tuple[str, str, int, int], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize mode snapshot to dictionary."""
        return {
            "mode": self.mode,
            "accepted_count": self.accepted_count,
            "total_score_micro": self.total_score_micro,
            "fold_digest": self.fold_digest,
            "weights_digest": self.weights_digest,
            "top_k_keys": [list(item) for item in self.top_k_keys],
        }


@dataclass(frozen=True)
class ParityAuditReport:
    """Aggregated comparison across single, micro, full, shuffled, sharded, and padded modes."""

    all_modes_equal: bool
    baseline_mode: str
    baseline_fold_digest: str
    baseline_weights_digest: str
    snapshots: tuple[ModeParitySnapshot, ...]
    mismatches: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize parity audit report."""
        return {
            "all_modes_equal": self.all_modes_equal,
            "baseline_mode": self.baseline_mode,
            "baseline_fold_digest": self.baseline_fold_digest,
            "baseline_weights_digest": self.baseline_weights_digest,
            "snapshots": [snap.to_dict() for snap in self.snapshots],
            "mismatches": list(self.mismatches),
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Combined verification report for parity, late withdrawal, and rollback fencing."""

    passed: bool
    six_mode_parity_ok: bool
    retraction_exact_ok: bool
    rollback_fencing_ok: bool
    idempotent_replay_ok: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault-replay verification report."""
        return {
            "passed": self.passed,
            "six_mode_parity_ok": self.six_mode_parity_ok,
            "retraction_exact_ok": self.retraction_exact_ok,
            "rollback_fencing_ok": self.rollback_fencing_ok,
            "idempotent_replay_ok": self.idempotent_replay_ok,
            "details": self.details,
        }


@dataclass(frozen=True)
class BenchReport:
    """Latency, throughput, and tracemalloc peak memory measurements."""

    total_items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    bytes_per_item: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark report."""
        return {
            "total_items": self.total_items,
            "batches": self.batches,
            "elapsed_ms": self.elapsed_ms,
            "throughput_items_per_sec": self.throughput_items_per_sec,
            "p95_batch_ms": self.p95_batch_ms,
            "peak_memory_kib": self.peak_memory_kib,
            "bytes_per_item": self.bytes_per_item,
        }
