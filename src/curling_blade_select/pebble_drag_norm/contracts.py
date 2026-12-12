"""Data contracts for anchor-centered pebble drag and curl swing normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NormConfig:
    """Configuration controlling precision and zero-variance guards during scaling."""

    min_std_floor: float = 1e-12
    decimal_precision: int = 34


@dataclass(frozen=True)
class MetricAnchorStats:
    """Shift-invariant two-pass statistics anchored to the canonical minimum reading."""

    metric_name: str
    count: int
    anchor_str: str
    mean_offset_str: str
    mean: float
    variance: float
    std: float
    is_zero_variance: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize anchor statistics for inspection and digest generation."""
        return {
            "metric_name": self.metric_name,
            "count": self.count,
            "anchor_str": self.anchor_str,
            "mean_offset_str": self.mean_offset_str,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "is_zero_variance": self.is_zero_variance,
        }


@dataclass(frozen=True)
class SheetScaleProfile:
    """Fitted normalization profile for a sheet or global candidate batch."""

    rink_sheet: str
    generation: int
    sample_count: int
    metrics: dict[str, MetricAnchorStats]
    profile_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize scale profile to a JSON-compatible dictionary."""
        return {
            "rink_sheet": self.rink_sheet,
            "generation": self.generation,
            "sample_count": self.sample_count,
            "metrics": {name: stat.to_dict() for name, stat in sorted(self.metrics.items())},
            "profile_digest": self.profile_digest,
        }


@dataclass(frozen=True)
class NormalizedBlade:
    """Normalized feature vector for a validated scraper blade candidate."""

    rink_sheet: str
    blade_sku: str
    pass_seq: int
    shard_id: int
    bevel_z: float
    hardness_z: float
    pebble_drag_z: float
    curl_swing_z: float
    raw_drag_coeff: float
    raw_curl_swing: float
    humidity_pct: float
    frost_index: float
    measured_ts: int

    def canonical_key(self) -> tuple[str, str, int]:
        """Return canonical candidate key."""
        return (self.rink_sheet, self.blade_sku, self.pass_seq)

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalized blade metrics."""
        return {
            "rink_sheet": self.rink_sheet,
            "blade_sku": self.blade_sku,
            "pass_seq": self.pass_seq,
            "shard_id": self.shard_id,
            "bevel_z": self.bevel_z,
            "hardness_z": self.hardness_z,
            "pebble_drag_z": self.pebble_drag_z,
            "curl_swing_z": self.curl_swing_z,
            "raw_drag_coeff": self.raw_drag_coeff,
            "raw_curl_swing": self.raw_curl_swing,
            "humidity_pct": self.humidity_pct,
            "frost_index": self.frost_index,
            "measured_ts": self.measured_ts,
        }
