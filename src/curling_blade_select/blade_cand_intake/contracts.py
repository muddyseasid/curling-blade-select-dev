"""Data contracts for curling ice-scraper blade candidate telemetry intake."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class IntakeConfig:
    """Validation bounds and sharding configuration for blade candidate intake."""

    num_shards: int = 4
    enforce_physical_bounds: bool = True
    min_bevel_deg: float = 10.0
    max_bevel_deg: float = 65.0
    min_hardness_hrc: float = 45.0
    max_hardness_hrc: float = 70.0
    min_ice_temp_c: float = -12.0
    max_ice_temp_c: float = -0.5
    min_pebble_mm: float = 0.2
    max_pebble_mm: float = 5.0
    min_hog_time_s: float = 8.0
    max_hog_time_s: float = 30.0
    min_humidity_pct: float = 0.0
    max_humidity_pct: float = 100.0
    min_frost_index: float = 0.0
    max_frost_index: float = 20.0


@dataclass(frozen=True)
class BladeCandidate:
    """Validated candidate scraper blade telemetry record for one curling sheet pass."""

    rink_sheet: str
    blade_sku: str
    pass_seq: int
    bevel_angle_deg: float
    steel_hardness_hrc: float
    ice_temp_c: float
    pebble_mm: float
    hog_time_s: float
    measured_ts: int
    humidity_pct: float = 45.0
    frost_index: float = 0.5
    shard_id: int = 0
    is_padding: bool = False
    blade_condition: str = "ready"

    def canonical_key(self) -> tuple[str, str, int]:
        """Return canonical identity tuple used for sorting and sharding."""
        return (self.rink_sheet, self.blade_sku, self.pass_seq)

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate record to a plain JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class RejectedCandidate:
    """Audit record describing why a raw blade candidate was filtered out."""

    rink_sheet: str
    blade_sku: str
    pass_seq: int
    reason: str


@dataclass(frozen=True)
class IntakeReport:
    """Structured summary produced after sanitizing and sharding a raw batch."""

    accepted: tuple[BladeCandidate, ...]
    rejected: tuple[RejectedCandidate, ...]
    masked_count: int
    non_finite_count: int
    causal_dropped_count: int
    out_of_range_count: int
    duplicate_dropped_count: int
    shard_counts: dict[int, int]

    def summary_dict(self) -> dict[str, Any]:
        """Return compact counts for API responses and benchmark telemetry."""
        return {
            "accepted_count": len(self.accepted),
            "rejected_count": len(self.rejected),
            "masked_count": self.masked_count,
            "non_finite_count": self.non_finite_count,
            "causal_dropped_count": self.causal_dropped_count,
            "out_of_range_count": self.out_of_range_count,
            "duplicate_dropped_count": self.duplicate_dropped_count,
            "shard_counts": dict(sorted(self.shard_counts.items())),
        }
