"""Shift-invariant two-pass sample-anchor normalization for pebble drag metrics."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
from typing import Sequence

from curling_blade_select.blade_cand_intake.contracts import BladeCandidate
from curling_blade_select.pebble_drag_norm.contracts import (
    MetricAnchorStats,
    NormConfig,
    NormalizedBlade,
    SheetScaleProfile,
)

_METRIC_NAMES = ("bevel", "hardness", "pebble_drag", "curl_swing")


def _to_decimal(value: float | Decimal) -> Decimal:
    """Convert float or Decimal cleanly to exact Decimal representation."""
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def extract_metric_bundle(candidate: BladeCandidate) -> dict[str, Decimal]:
    """Derive exact Decimal metric values from a validated BladeCandidate."""
    bevel = _to_decimal(candidate.bevel_angle_deg)
    hardness = _to_decimal(candidate.steel_hardness_hrc)
    ice_temp = _to_decimal(candidate.ice_temp_c)
    pebble = _to_decimal(candidate.pebble_mm)
    hog_time = _to_decimal(candidate.hog_time_s)

    pebble_drag = (
        pebble * Decimal("0.45")
        + hog_time * Decimal("0.55")
        - ice_temp * Decimal("0.10")
    )
    curl_swing = (
        hog_time * Decimal("0.65")
        - pebble * Decimal("0.35")
        + bevel * Decimal("0.05")
    )
    return {
        "bevel": bevel,
        "hardness": hardness,
        "pebble_drag": pebble_drag,
        "curl_swing": curl_swing,
    }


def compute_anchor_stats(
    metric_name: str,
    values: Sequence[float | Decimal],
    config: NormConfig | None = None,
) -> MetricAnchorStats:
    """Compute shift-invariant statistics anchored to the canonical minimum value."""
    cfg = config or NormConfig()
    count = len(values)
    if count == 0:
        return MetricAnchorStats(
            metric_name=metric_name,
            count=0,
            anchor_str="0",
            mean_offset_str="0",
            mean=0.0,
            variance=0.0,
            std=0.0,
            is_zero_variance=True,
        )

    with localcontext() as ctx:
        ctx.prec = cfg.decimal_precision
        dec_values = sorted(_to_decimal(v) for v in values)
        anchor = dec_values[0]
        deltas = [val - anchor for val in dec_values]
        mean_offset = sum(deltas, Decimal("0")) / Decimal(count)

        sq_sum = Decimal("0")
        for delta in deltas:
            centered = delta - mean_offset
            sq_sum += centered * centered

        variance_dec = sq_sum / Decimal(count)
        floor_sq = _to_decimal(cfg.min_std_floor) ** 2
        if variance_dec <= floor_sq:
            std_dec = Decimal("0")
            is_zero_var = True
        else:
            std_dec = variance_dec.sqrt()
            is_zero_var = False

        mean_dec = anchor + mean_offset
        return MetricAnchorStats(
            metric_name=metric_name,
            count=count,
            anchor_str=format(anchor, "f"),
            mean_offset_str=format(mean_offset, "f"),
            mean=float(mean_dec),
            variance=float(variance_dec),
            std=float(std_dec),
            is_zero_variance=is_zero_var,
        )


class PebbleDragNormalizer:
    """Fits and applies shift-invariant scaling with generation-aware profile history."""

    def __init__(self, config: NormConfig | None = None) -> None:
        self._config = config or NormConfig()
        self._generation = 0
        self._profiles_by_gen: dict[int, SheetScaleProfile] = {}

    @property
    def current_generation(self) -> int:
        """Return the active grooming generation fence."""
        return self._generation

    @property
    def latest_profile(self) -> SheetScaleProfile | None:
        """Return the most recently fitted scale profile at or below active generation."""
        return self._profiles_by_gen.get(self._generation)

    def fit_profile(
        self,
        candidates: Sequence[BladeCandidate],
        rink_sheet: str = "__all__",
        generation: int | None = None,
    ) -> SheetScaleProfile:
        """Fit two-pass anchor statistics across canonically ordered candidates."""
        target_gen = self._generation if generation is None else generation
        if target_gen < self._generation:
            raise ValueError(
                f"Stale generation {target_gen} behind active generation {self._generation}"
            )
        ordered = sorted(candidates, key=lambda c: c.canonical_key())
        buckets: dict[str, list[Decimal]] = {name: [] for name in _METRIC_NAMES}
        for cand in ordered:
            bundle = extract_metric_bundle(cand)
            for name in _METRIC_NAMES:
                buckets[name].append(bundle[name])

        metrics = {
            name: compute_anchor_stats(name, buckets[name], self._config)
            for name in _METRIC_NAMES
        }
        payload = {
            "rink_sheet": rink_sheet,
            "sample_count": len(ordered),
            "metrics": {
                name: {
                    "count": stat.count,
                    "variance": round(stat.variance, 12),
                    "std": round(stat.std, 12),
                    "is_zero_variance": stat.is_zero_variance,
                }
                for name, stat in sorted(metrics.items())
            },
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        profile = SheetScaleProfile(
            rink_sheet=rink_sheet,
            generation=target_gen,
            sample_count=len(ordered),
            metrics=metrics,
            profile_digest=digest,
        )
        self._generation = target_gen
        self._profiles_by_gen[target_gen] = profile
        return profile

    def _scale_value(self, value: Decimal, stats: MetricAnchorStats) -> float:
        """Compute shift-invariant z-score using anchor and centered mean offset."""
        if stats.count == 0 or stats.is_zero_variance or stats.std <= self._config.min_std_floor:
            return 0.0
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            anchor = Decimal(stats.anchor_str)
            mean_offset = Decimal(stats.mean_offset_str)
            std_dec = _to_decimal(stats.std)
            centered = (value - anchor) - mean_offset
            return float(centered / std_dec)

    def transform(
        self,
        candidates: Sequence[BladeCandidate],
        profile: SheetScaleProfile,
    ) -> tuple[NormalizedBlade, ...]:
        """Transform candidates into normalized feature records under a fitted profile."""
        ordered = sorted(candidates, key=lambda c: c.canonical_key())
        results: list[NormalizedBlade] = []
        for cand in ordered:
            bundle = extract_metric_bundle(cand)
            results.append(
                NormalizedBlade(
                    rink_sheet=cand.rink_sheet,
                    blade_sku=cand.blade_sku,
                    pass_seq=cand.pass_seq,
                    shard_id=cand.shard_id,
                    bevel_z=self._scale_value(bundle["bevel"], profile.metrics["bevel"]),
                    hardness_z=self._scale_value(bundle["hardness"], profile.metrics["hardness"]),
                    pebble_drag_z=self._scale_value(
                        bundle["pebble_drag"], profile.metrics["pebble_drag"]
                    ),
                    curl_swing_z=self._scale_value(
                        bundle["curl_swing"], profile.metrics["curl_swing"]
                    ),
                    raw_drag_coeff=float(bundle["pebble_drag"]),
                    raw_curl_swing=float(bundle["curl_swing"]),
                    humidity_pct=cand.humidity_pct,
                    frost_index=cand.frost_index,
                    measured_ts=cand.measured_ts,
                )
            )
        return tuple(results)

    def fit_transform(
        self,
        candidates: Sequence[BladeCandidate],
        rink_sheet: str = "__all__",
        generation: int | None = None,
    ) -> tuple[SheetScaleProfile, tuple[NormalizedBlade, ...]]:
        """Fit a shift-invariant scale profile and immediately transform candidates."""
        profile = self.fit_profile(candidates, rink_sheet=rink_sheet, generation=generation)
        return profile, self.transform(candidates, profile)

    def rollback_to_generation(self, target_generation: int) -> int:
        """Reset normalizer fence and discard scale profiles beyond target_generation."""
        if target_generation < 0:
            raise ValueError("target_generation must be non-negative")
        stale_keys = [gen for gen in self._profiles_by_gen if gen > target_generation]
        for gen in stale_keys:
            del self._profiles_by_gen[gen]
        self._generation = target_generation
        return len(stale_keys)
