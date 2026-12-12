"""Data contracts for warm-restart clipped ranking-weight gradient updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from curling_blade_select.sheet_shard_fold.contracts import RankingWeights


class StaleGenerationError(RuntimeError):
    """Raised when a gradient stage or step targets an outdated grooming generation."""


@dataclass(frozen=True)
class RankStepConfig:
    """Hyperparameters for warm-restart cosine step decay and coordinate clipping."""

    base_learning_rate: float = 0.08
    min_learning_rate: float = 0.01
    restart_period: int = 4
    coordinate_clip: float = 0.35
    min_weight_floor: float = 0.05
    max_weight_ceiling: float = 0.85


@dataclass(frozen=True)
class StagedGradientSummary:
    """Snapshot of currently accumulated micro-batch gradients before commit."""

    generation: int
    staged_count: int
    grad_sums_micro: dict[str, int]
    staged_batches: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize staged accumulator counters."""
        return {
            "generation": self.generation,
            "staged_count": self.staged_count,
            "grad_sums_micro": dict(sorted(self.grad_sums_micro.items())),
            "staged_batches": self.staged_batches,
        }


@dataclass(frozen=True)
class RankStepOutcome:
    """Result returned after applying a coordinate-clipped ranking weight step."""

    generation: int
    step_index: int
    learning_rate: float
    sample_count: int
    raw_gradients: dict[str, float]
    clipped_gradients: dict[str, float]
    weights: RankingWeights
    weights_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize ranking step outcome for API and persistence snapshots."""
        return {
            "generation": self.generation,
            "step_index": self.step_index,
            "learning_rate": self.learning_rate,
            "sample_count": self.sample_count,
            "raw_gradients": dict(sorted(self.raw_gradients.items())),
            "clipped_gradients": dict(sorted(self.clipped_gradients.items())),
            "weights": self.weights.to_dict(),
            "weights_digest": self.weights_digest,
        }
