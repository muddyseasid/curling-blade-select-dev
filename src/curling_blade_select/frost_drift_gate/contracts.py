"""Data contracts for arena frost drift monitoring and safe sheet weighting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class StaleVersionError(RuntimeError):
    """Raised when frost-gate evaluation targets a grooming version behind active fence."""


@dataclass(frozen=True)
class FrostGateConfig:
    """Thresholds controlling frost outlier quarantine and exponential temperature."""

    max_frost_index: float = 3.5
    max_humidity_drift: float = 18.0
    outlier_spread_ratio: float = 2.5
    softmax_temperature: float = 1.0
    baseline_humidity_pct: float = 45.0


@dataclass(frozen=True)
class SheetFrostMetric:
    """Per-sheet frost buildup, humidity drift, and quarantine decision."""

    rink_sheet: str
    sample_count: int
    mean_frost_index: float
    mean_humidity_pct: float
    humidity_drift: float
    raw_logit: float
    weight: float
    quarantined: bool
    quarantine_reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-sheet frost metric to a JSON-compatible dictionary."""
        return {
            "rink_sheet": self.rink_sheet,
            "sample_count": self.sample_count,
            "mean_frost_index": self.mean_frost_index,
            "mean_humidity_pct": self.mean_humidity_pct,
            "humidity_drift": self.humidity_drift,
            "raw_logit": self.raw_logit,
            "weight": self.weight,
            "quarantined": self.quarantined,
            "quarantine_reason": self.quarantine_reason,
        }


@dataclass(frozen=True)
class FrostDriftReport:
    """Cross-sheet frost drift assessment and normalized active sheet weights."""

    grooming_version: int
    baseline_humidity_pct: float
    active_weights: dict[str, float]
    quarantined_sheets: tuple[str, ...]
    sheet_metrics: tuple[SheetFrostMetric, ...]
    drift_alert: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize frost drift report for API responses and audits."""
        return {
            "grooming_version": self.grooming_version,
            "baseline_humidity_pct": self.baseline_humidity_pct,
            "active_weights": dict(sorted(self.active_weights.items())),
            "quarantined_sheets": list(self.quarantined_sheets),
            "sheet_metrics": [item.to_dict() for item in self.sheet_metrics],
            "drift_alert": self.drift_alert,
        }
