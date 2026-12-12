"""Fixed-point 10^11 micro-drag associative reduction, Top-K ranking, and retraction."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
from typing import Mapping, Sequence

from curling_blade_select.pebble_drag_norm.contracts import NormalizedBlade
from curling_blade_select.sheet_shard_fold.contracts import (
    MICRO_DRAG_SCALE,
    RankedBladeChoice,
    RankingWeights,
    ScoredBlade,
    ShardFoldState,
)

_SCALE_DEC = Decimal(MICRO_DRAG_SCALE)
_FEATURE_KEYS = ("bevel_balance", "steel_rigidity", "pebble_drag", "curl_swing")


def quantize_micro_drag(value: float | Decimal) -> int:
    """Quantize a scalar float or Decimal into exact 10^11 integer micro-drag units."""
    dec_val = value if isinstance(value, Decimal) else Decimal(str(value))
    return int((dec_val * _SCALE_DEC).to_integral_value(rounding=ROUND_HALF_EVEN))


def _compute_fold_digest(
    count: int,
    total_score_micro: int,
    feature_sums_micro: Mapping[str, int],
    sheet_score_micro: Mapping[str, int],
    entries: Sequence[ScoredBlade],
) -> str:
    payload = {
        "count": count,
        "total_score_micro": total_score_micro,
        "feature_sums_micro": {k: feature_sums_micro[k] for k in _FEATURE_KEYS},
        "sheet_score_micro": {k: sheet_score_micro[k] for k in sorted(sheet_score_micro)},
        "entry_keys": [
            [e.rink_sheet, e.blade_sku, e.pass_seq, e.score_micro]
            for e in sorted(entries, key=lambda item: item.canonical_key())
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _build_state(shard_id: int, generation: int, entries: Sequence[ScoredBlade]) -> ShardFoldState:
    ordered = tuple(sorted(entries, key=lambda item: item.canonical_key()))
    total_score = 0
    feat_sums = {k: 0 for k in _FEATURE_KEYS}
    s_scores: dict[str, int] = {}
    s_counts: dict[str, int] = {}
    s_frost: dict[str, int] = {}
    s_hum: dict[str, int] = {}

    for item in ordered:
        total_score += item.score_micro
        feat_sums["bevel_balance"] += item.bevel_micro
        feat_sums["steel_rigidity"] += item.hardness_micro
        feat_sums["pebble_drag"] += item.drag_micro
        feat_sums["curl_swing"] += item.curl_micro
        sheet = item.rink_sheet
        s_scores[sheet] = s_scores.get(sheet, 0) + item.score_micro
        s_counts[sheet] = s_counts.get(sheet, 0) + 1
        s_frost[sheet] = s_frost.get(sheet, 0) + quantize_micro_drag(item.frost_index)
        s_hum[sheet] = s_hum.get(sheet, 0) + quantize_micro_drag(item.humidity_pct)

    digest = _compute_fold_digest(len(ordered), total_score, feat_sums, s_scores, ordered)
    return ShardFoldState(
        shard_id=shard_id,
        generation=generation,
        count=len(ordered),
        total_score_micro=total_score,
        feature_sums_micro=feat_sums,
        sheet_score_micro=s_scores,
        sheet_counts=s_counts,
        sheet_frost_micro=s_frost,
        sheet_humidity_micro=s_hum,
        entries=ordered,
        fold_digest=digest,
    )


def merge_shard_states(
    states: Sequence[ShardFoldState],
    generation: int | None = None,
) -> ShardFoldState:
    """Associatively merge shard fold states with canonical deduplication by blade key."""
    if not states:
        return _build_state(-1, 0 if generation is None else generation, ())
    target_gen = states[0].generation if generation is None else generation
    merged: dict[tuple[str, str, int], ScoredBlade] = {}
    for state in states:
        for entry in state.entries:
            merged.setdefault(entry.canonical_key(), entry)
    return _build_state(-1, target_gen, list(merged.values()))


class SheetShardFolder:
    """Scores normalized blades in fixed-point integers, merges shards, and ranks Top-K."""

    def __init__(self, generation: int = 0) -> None:
        self._generation = generation
        self._active_by_gen: dict[int, ShardFoldState] = {}

    @property
    def current_generation(self) -> int:
        return self._generation

    @property
    def active_state(self) -> ShardFoldState | None:
        return self._active_by_gen.get(self._generation)

    def score_blade(self, blade: NormalizedBlade, weights: RankingWeights) -> ScoredBlade:
        """Convert normalized blade features into exact fixed-point integer score."""
        bevel_m = quantize_micro_drag(blade.bevel_z)
        hard_m = quantize_micro_drag(blade.hardness_z)
        drag_m = quantize_micro_drag(blade.pebble_drag_z)
        curl_m = quantize_micro_drag(blade.curl_swing_z)
        composite = (
            Decimal(bevel_m) * Decimal(str(weights.bevel_balance))
            + Decimal(hard_m) * Decimal(str(weights.steel_rigidity))
            + Decimal(drag_m) * Decimal(str(weights.pebble_drag))
            + Decimal(curl_m) * Decimal(str(weights.curl_swing))
        )
        score_micro = int(composite.to_integral_value(rounding=ROUND_HALF_EVEN))
        return ScoredBlade(
            rink_sheet=blade.rink_sheet,
            blade_sku=blade.blade_sku,
            pass_seq=blade.pass_seq,
            shard_id=blade.shard_id,
            score_micro=score_micro,
            score=score_micro / MICRO_DRAG_SCALE,
            bevel_micro=bevel_m,
            hardness_micro=hard_m,
            drag_micro=drag_m,
            curl_micro=curl_m,
            frost_index=blade.frost_index,
            humidity_pct=blade.humidity_pct,
        )

    def fold_batch(
        self,
        blades: Sequence[NormalizedBlade],
        weights: RankingWeights,
        shard_id: int = -1,
        generation: int | None = None,
    ) -> ShardFoldState:
        """Fold a batch of normalized blades into an associative ShardFoldState."""
        target_gen = self._generation if generation is None else generation
        state = _build_state(shard_id, target_gen, [self.score_blade(b, weights) for b in blades])
        if shard_id == -1:
            self._generation = target_gen
            self._active_by_gen[target_gen] = state
        return state

    def fold_by_shards(
        self,
        blades: Sequence[NormalizedBlade],
        weights: RankingWeights,
        generation: int | None = None,
    ) -> tuple[dict[int, ShardFoldState], ShardFoldState]:
        """Partition normalized blades by shard_id, fold each shard, and merge associatively."""
        target_gen = self._generation if generation is None else generation
        buckets: dict[int, list[NormalizedBlade]] = {}
        for blade in blades:
            buckets.setdefault(blade.shard_id, []).append(blade)
        per_shard = {
            sid: self.fold_batch(buckets[sid], weights=weights, shard_id=sid, generation=target_gen)
            for sid in sorted(buckets)
        }
        merged = merge_shard_states(list(per_shard.values()), generation=target_gen)
        self._generation = target_gen
        self._active_by_gen[target_gen] = merged
        return per_shard, merged

    def retract_blades(
        self,
        state: ShardFoldState,
        withdrawn_keys: Sequence[tuple[str, str, int]],
    ) -> ShardFoldState:
        """Remove withdrawn blade keys by exact integer subtraction and rebuild canonical state."""
        drop_set = set(withdrawn_keys)
        if not drop_set:
            return state
        remaining: list[ScoredBlade] = []
        total_score = state.total_score_micro
        feat_sums = dict(state.feature_sums_micro)
        s_scores = dict(state.sheet_score_micro)
        s_counts = dict(state.sheet_counts)
        s_frost = dict(state.sheet_frost_micro)
        s_hum = dict(state.sheet_humidity_micro)

        for entry in state.entries:
            if entry.canonical_key() not in drop_set:
                remaining.append(entry)
                continue
            total_score -= entry.score_micro
            feat_sums["bevel_balance"] -= entry.bevel_micro
            feat_sums["steel_rigidity"] -= entry.hardness_micro
            feat_sums["pebble_drag"] -= entry.drag_micro
            feat_sums["curl_swing"] -= entry.curl_micro
            sheet = entry.rink_sheet
            s_scores[sheet] -= entry.score_micro
            s_counts[sheet] -= 1
            s_frost[sheet] -= quantize_micro_drag(entry.frost_index)
            s_hum[sheet] -= quantize_micro_drag(entry.humidity_pct)
            if s_counts[sheet] <= 0:
                for bucket in (s_counts, s_scores, s_frost, s_hum):
                    bucket.pop(sheet, None)

        ordered = tuple(remaining)
        digest = _compute_fold_digest(len(ordered), total_score, feat_sums, s_scores, ordered)
        updated = ShardFoldState(
            shard_id=state.shard_id,
            generation=state.generation,
            count=len(ordered),
            total_score_micro=total_score,
            feature_sums_micro=feat_sums,
            sheet_score_micro=s_scores,
            sheet_counts=s_counts,
            sheet_frost_micro=s_frost,
            sheet_humidity_micro=s_hum,
            entries=ordered,
            fold_digest=digest,
        )
        if updated.shard_id == -1:
            self._active_by_gen[updated.generation] = updated
        return updated

    def select_top_k(
        self,
        state: ShardFoldState,
        top_k: int = 5,
        sheet_weights: Mapping[str, float] | None = None,
        quarantined_sheets: Sequence[str] = (),
    ) -> tuple[RankedBladeChoice, ...]:
        """Rank active blades with deterministic tie-breaking and optional sheet weights."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        blocked = set(quarantined_sheets)
        rows: list[tuple[int, str, str, int, float]] = []
        for entry in state.entries:
            if entry.rink_sheet in blocked:
                continue
            w = 1.0 if sheet_weights is None else float(sheet_weights.get(entry.rink_sheet, 1.0))
            w_micro = int(
                (Decimal(entry.score_micro) * Decimal(str(w))).to_integral_value(
                    rounding=ROUND_HALF_EVEN
                )
            )
            rows.append((w_micro, entry.blade_sku, entry.rink_sheet, entry.pass_seq, w))
        rows.sort(key=lambda r: (-r[0], r[1], r[2], r[3]))
        return tuple(
            RankedBladeChoice(idx, sheet, sku, seq, w_micro, w_micro / MICRO_DRAG_SCALE, w_val)
            for idx, (w_micro, sku, sheet, seq, w_val) in enumerate(rows[:top_k], start=1)
        )

    def rollback_to_generation(self, target_generation: int) -> int:
        """Discard fold snapshots newer than target_generation and fence active state."""
        if target_generation < 0:
            raise ValueError("target_generation must be non-negative")
        stale = [gen for gen in self._active_by_gen if gen > target_generation]
        for gen in stale:
            del self._active_by_gen[gen]
        self._generation = target_generation
        return len(stale)
