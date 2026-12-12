"""Data contracts for fixed-point micro-drag sharded blade reduction and Top-K selection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

MICRO_DRAG_SCALE = 10**11


@dataclass(frozen=True)
class RankingWeights:
    """Linear preference weights applied to normalized curling blade features."""

    bevel_balance: float = 0.28
    steel_rigidity: float = 0.22
    pebble_drag: float = 0.30
    curl_swing: float = 0.20

    def to_dict(self) -> dict[str, float]:
        """Serialize weights to a deterministic dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RankingWeights:
        """Build RankingWeights from a serialized mapping."""
        return cls(
            bevel_balance=float(data.get("bevel_balance", 0.28)),
            steel_rigidity=float(data.get("steel_rigidity", 0.22)),
            pebble_drag=float(data.get("pebble_drag", 0.30)),
            curl_swing=float(data.get("curl_swing", 0.20)),
        )


@dataclass(frozen=True)
class ScoredBlade:
    """Candidate blade scored in exact 10^11 fixed-point micro-drag integer units."""

    rink_sheet: str
    blade_sku: str
    pass_seq: int
    shard_id: int
    score_micro: int
    score: float
    bevel_micro: int
    hardness_micro: int
    drag_micro: int
    curl_micro: int
    frost_index: float
    humidity_pct: float

    def canonical_key(self) -> tuple[str, str, int]:
        """Return canonical candidate key."""
        return (self.rink_sheet, self.blade_sku, self.pass_seq)

    def to_dict(self) -> dict[str, Any]:
        """Serialize scored candidate to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ShardFoldState:
    """Associative fixed-point integer reduction state for one shard or merged shards."""

    shard_id: int
    generation: int
    count: int
    total_score_micro: int
    feature_sums_micro: dict[str, int]
    sheet_score_micro: dict[str, int]
    sheet_counts: dict[str, int]
    sheet_frost_micro: dict[str, int]
    sheet_humidity_micro: dict[str, int]
    entries: tuple[ScoredBlade, ...]
    fold_digest: str

    def summary_dict(self) -> dict[str, Any]:
        """Return compact JSON-serializable shard reduction summary."""
        return {
            "shard_id": self.shard_id,
            "generation": self.generation,
            "count": self.count,
            "total_score_micro": self.total_score_micro,
            "feature_sums_micro": dict(sorted(self.feature_sums_micro.items())),
            "sheet_counts": dict(sorted(self.sheet_counts.items())),
            "fold_digest": self.fold_digest,
        }


@dataclass(frozen=True)
class RankedBladeChoice:
    """Final ranked scraper blade recommendation item with deterministic rank order."""

    rank: int
    rink_sheet: str
    blade_sku: str
    pass_seq: int
    score_micro: int
    score: float
    sheet_weight: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommendation choice to JSON-compatible dictionary."""
        return asdict(self)
