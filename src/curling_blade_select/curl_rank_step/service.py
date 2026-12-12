"""Warm-restart coordinate-clipped micro-batch ranking gradient accumulator."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
import math
from typing import Mapping, Sequence

from curling_blade_select.curl_rank_step.contracts import (
    RankStepConfig,
    RankStepOutcome,
    StagedGradientSummary,
    StaleGenerationError,
)
from curling_blade_select.sheet_shard_fold.contracts import (
    MICRO_DRAG_SCALE,
    RankingWeights,
    ScoredBlade,
    ShardFoldState,
)

_FEATURE_NAMES = ("bevel_balance", "steel_rigidity", "pebble_drag", "curl_swing")
_SCALE_DEC = Decimal(MICRO_DRAG_SCALE)


def compute_warm_restart_lr(step_index: int, config: RankStepConfig) -> float:
    """Compute periodic cosine warm-restart learning rate for a given step index."""
    if config.restart_period <= 0:
        raise ValueError("restart_period must be positive")
    cycle_pos = step_index % config.restart_period
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * cycle_pos / config.restart_period))
    lr = config.min_learning_rate + (
        config.base_learning_rate - config.min_learning_rate
    ) * cosine_factor
    return round(lr, 10)


def _weights_digest(weights: RankingWeights) -> str:
    """Compute deterministic SHA-256 digest of ranking weights."""
    encoded = json.dumps(weights.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _quantize_dec(value: Decimal) -> int:
    """Convert Decimal to fixed-point integer micro-drag unit."""
    return int((value * _SCALE_DEC).to_integral_value(rounding=ROUND_HALF_EVEN))


@dataclass(frozen=True)
class _GenerationCheckpoint:
    """Internal snapshot used for exact weight and step restoration on rollback."""

    generation: int
    step_index: int
    weights: RankingWeights


class CurlRankStepAccumulator:
    """Accumulates fixed-point micro-batch gradients with generation fencing and rollback."""

    def __init__(
        self,
        initial_weights: RankingWeights | None = None,
        config: RankStepConfig | None = None,
    ) -> None:
        self._config = config or RankStepConfig()
        self._weights = initial_weights or RankingWeights()
        self._generation = 0
        self._step_index = 0
        self._staged_grad_micro: dict[str, int] = {k: 0 for k in _FEATURE_NAMES}
        self._staged_count = 0
        self._staged_batches = 0
        self._staged_keys: set[tuple[str, str, int]] = set()
        self._checkpoints: dict[int, _GenerationCheckpoint] = {
            0: _GenerationCheckpoint(generation=0, step_index=0, weights=self._weights)
        }

    @property
    def current_generation(self) -> int:
        """Return active grooming generation fence."""
        return self._generation

    @property
    def step_index(self) -> int:
        """Return completed warm-restart step count."""
        return self._step_index

    @property
    def weights(self) -> RankingWeights:
        """Return current committed ranking weights."""
        return self._weights

    def staged_summary(self) -> StagedGradientSummary:
        """Return a snapshot of uncommitted micro-batch gradient buffers."""
        return StagedGradientSummary(
            generation=self._generation,
            staged_count=self._staged_count,
            grad_sums_micro=dict(self._staged_grad_micro),
            staged_batches=self._staged_batches,
        )

    def clear_staged(self) -> None:
        """Wipe all uncommitted staged micro-batch gradient buffers."""
        self._staged_grad_micro = {k: 0 for k in _FEATURE_NAMES}
        self._staged_count = 0
        self._staged_batches = 0
        self._staged_keys.clear()

    def _entry_target_micro(
        self,
        entry: ScoredBlade,
        target_scores: Mapping[tuple[str, str, int], float] | None,
    ) -> int:
        """Derive deterministic target score in fixed-point integer units."""
        if target_scores is not None and entry.canonical_key() in target_scores:
            return _quantize_dec(Decimal(str(target_scores[entry.canonical_key()])))
        # Domain target favors balanced drag/curl glide with lower frost drag penalty.
        target_dec = (
            Decimal(entry.drag_micro) * Decimal("0.34")
            + Decimal(entry.curl_micro) * Decimal("0.24")
            + Decimal(entry.bevel_micro) * Decimal("0.24")
            + Decimal(entry.hardness_micro) * Decimal("0.18")
            - Decimal(str(entry.frost_index)) * Decimal("0.02") * _SCALE_DEC
        )
        return int(target_dec.to_integral_value(rounding=ROUND_HALF_EVEN))

    def stage_entries(
        self,
        entries: Sequence[ScoredBlade],
        generation: int,
        target_scores: Mapping[tuple[str, str, int], float] | None = None,
    ) -> StagedGradientSummary:
        """Accumulate exact integer micro-batch gradients under active generation fence."""
        if generation != self._generation:
            raise StaleGenerationError(
                f"Cannot stage gradients for generation {generation}; active is {self._generation}"
            )
        ordered = sorted(entries, key=lambda item: item.canonical_key())
        added = 0
        for entry in ordered:
            key = entry.canonical_key()
            if key in self._staged_keys:
                continue
            self._staged_keys.add(key)
            target_micro = self._entry_target_micro(entry, target_scores)
            residual_dec = Decimal(entry.score_micro - target_micro) / _SCALE_DEC

            feature_micros = {
                "bevel_balance": entry.bevel_micro,
                "steel_rigidity": entry.hardness_micro,
                "pebble_drag": entry.drag_micro,
                "curl_swing": entry.curl_micro,
            }
            for feat_name, feat_micro in feature_micros.items():
                grad_dec = residual_dec * (Decimal(feat_micro) / _SCALE_DEC)
                self._staged_grad_micro[feat_name] += _quantize_dec(grad_dec)
            added += 1

        if added > 0:
            self._staged_count += added
            self._staged_batches += 1
        return self.staged_summary()

    def stage_fold_state(
        self,
        fold_state: ShardFoldState,
        generation: int,
        target_scores: Mapping[tuple[str, str, int], float] | None = None,
    ) -> StagedGradientSummary:
        """Stage all scored entries from a ShardFoldState into the gradient buffer."""
        return self.stage_entries(
            fold_state.entries,
            generation=generation,
            target_scores=target_scores,
        )

    def apply_step(self, generation: int) -> RankStepOutcome:
        """Apply coordinate-clipped warm-restart update and advance grooming generation."""
        if generation != self._generation:
            raise StaleGenerationError(
                f"Cannot apply step for generation {generation}; active is {self._generation}"
            )

        lr = compute_warm_restart_lr(self._step_index, self._config)
        sample_count = self._staged_count
        raw_grads: dict[str, float] = {}
        clipped_grads: dict[str, float] = {}

        if sample_count == 0:
            for name in _FEATURE_NAMES:
                raw_grads[name] = 0.0
                clipped_grads[name] = 0.0
            next_weights = self._weights
        else:
            clip_bound = Decimal(str(self._config.coordinate_clip))
            lr_dec = Decimal(str(lr))
            current_map = self._weights.to_dict()
            updated_dec: dict[str, Decimal] = {}

            for name in _FEATURE_NAMES:
                mean_grad = Decimal(self._staged_grad_micro[name]) / (
                    Decimal(sample_count) * _SCALE_DEC
                )
                clipped = max(-clip_bound, min(clip_bound, mean_grad))
                raw_grads[name] = float(
                    mean_grad.quantize(Decimal("0.00000000001"), rounding=ROUND_HALF_EVEN)
                )
                clipped_grads[name] = float(
                    clipped.quantize(Decimal("0.00000000001"), rounding=ROUND_HALF_EVEN)
                )
                raw_w = Decimal(str(current_map[name])) - lr_dec * clipped
                clamped_w = max(
                    Decimal(str(self._config.min_weight_floor)),
                    min(Decimal(str(self._config.max_weight_ceiling)), raw_w),
                )
                updated_dec[name] = clamped_w

            weight_total = sum(updated_dec.values(), Decimal("0"))
            norm_weights = {
                name: float(
                    (val / weight_total).quantize(
                        Decimal("0.00000000001"), rounding=ROUND_HALF_EVEN
                    )
                )
                for name, val in updated_dec.items()
            }
            next_weights = RankingWeights.from_dict(norm_weights)

        next_gen = self._generation + 1
        next_step = self._step_index + 1
        self._weights = next_weights
        self._generation = next_gen
        self._step_index = next_step
        self._checkpoints[next_gen] = _GenerationCheckpoint(
            generation=next_gen,
            step_index=next_step,
            weights=next_weights,
        )
        self.clear_staged()

        return RankStepOutcome(
            generation=next_gen,
            step_index=next_step,
            learning_rate=lr,
            sample_count=sample_count,
            raw_gradients=raw_grads,
            clipped_gradients=clipped_grads,
            weights=next_weights,
            weights_digest=_weights_digest(next_weights),
        )

    def rollback_to_generation(
        self,
        target_generation: int,
        restored_weights: RankingWeights | None = None,
    ) -> int:
        """Wipe staged buffers and restore weights/generation fence to target_generation."""
        if target_generation < 0:
            raise ValueError("target_generation must be non-negative")
        self.clear_staged()
        stale = [gen for gen in self._checkpoints if gen > target_generation]
        for gen in stale:
            del self._checkpoints[gen]

        checkpoint = self._checkpoints.get(target_generation)
        if checkpoint is not None:
            self._weights = restored_weights or checkpoint.weights
            self._step_index = checkpoint.step_index
        elif restored_weights is not None:
            self._weights = restored_weights
            self._step_index = target_generation
        else:
            self._step_index = target_generation

        self._generation = target_generation
        self._checkpoints[target_generation] = _GenerationCheckpoint(
            generation=target_generation,
            step_index=self._step_index,
            weights=self._weights,
        )
        return len(stale)
