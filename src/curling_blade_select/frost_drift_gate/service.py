"""Frost buildup drift monitoring, max-shifted exponential weights, and quarantine."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median
from typing import Mapping

from curling_blade_select.frost_drift_gate.contracts import (
    FrostDriftReport,
    FrostGateConfig,
    SheetFrostMetric,
    StaleVersionError,
)
from curling_blade_select.sheet_shard_fold.contracts import (
    MICRO_DRAG_SCALE,
    ShardFoldState,
)


def compute_safe_sheet_weights(
    sheet_logits: Mapping[str, float],
    temperature: float = 1.0,
) -> dict[str, float]:
    """Compute overflow/underflow-safe max-shifted exponential weights across sheets."""
    if not sheet_logits:
        return {}
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")

    ordered_keys = sorted(sheet_logits.keys())
    scaled: dict[str, float] = {}
    for key in ordered_keys:
        val = float(sheet_logits[key])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite logit for sheet {key!r}")
        scaled[key] = val / temperature

    max_val = max(scaled.values())
    exps: dict[str, float] = {}
    total = 0.0
    for key in ordered_keys:
        shifted = scaled[key] - max_val
        # Clamp deep negative exponents cleanly to zero to avoid subnormal jitter.
        weight_raw = 0.0 if shifted < -745.0 else math.exp(shifted)
        exps[key] = weight_raw
        total += weight_raw

    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(ordered_keys)
        return {key: uniform for key in ordered_keys}

    return {key: exps[key] / total for key in ordered_keys}


@dataclass(frozen=True)
class _VersionDriftSnapshot:
    """Internal snapshot stored per grooming version to enable exact rollback."""

    grooming_version: int
    baseline_humidity_pct: float
    quarantined_sheets: tuple[str, ...]


class FrostDriftGate:
    """Monitors cross-batch humidity frost drift and quarantines frosted outlier sheets."""

    def __init__(self, config: FrostGateConfig | None = None) -> None:
        self._config = config or FrostGateConfig()
        self._active_version = 0
        self._baseline_humidity = self._config.baseline_humidity_pct
        self._quarantined_sheets: tuple[str, ...] = ()
        self._history: dict[int, _VersionDriftSnapshot] = {
            0: _VersionDriftSnapshot(
                grooming_version=0,
                baseline_humidity_pct=self._baseline_humidity,
                quarantined_sheets=(),
            )
        }

    @property
    def active_version(self) -> int:
        """Return active grooming version fence."""
        return self._active_version

    @property
    def baseline_humidity_pct(self) -> float:
        """Return active arena baseline relative humidity percentage."""
        return self._baseline_humidity

    @property
    def quarantined_sheets(self) -> tuple[str, ...]:
        """Return currently quarantined rink sheet identifiers."""
        return self._quarantined_sheets

    def evaluate_fold(
        self,
        fold_state: ShardFoldState,
        grooming_version: int,
        logit_overrides: Mapping[str, float] | None = None,
    ) -> FrostDriftReport:
        """Evaluate frost buildup per sheet, quarantine outliers, and weight active sheets."""
        if grooming_version < self._active_version:
            raise StaleVersionError(
                f"Stale grooming_version {grooming_version} behind active {self._active_version}"
            )

        sheets = sorted(fold_state.sheet_counts.keys())
        if not sheets:
            self._active_version = grooming_version
            self._quarantined_sheets = ()
            self._history[grooming_version] = _VersionDriftSnapshot(
                grooming_version=grooming_version,
                baseline_humidity_pct=self._baseline_humidity,
                quarantined_sheets=(),
            )
            return FrostDriftReport(
                grooming_version=grooming_version,
                baseline_humidity_pct=self._baseline_humidity,
                active_weights={},
                quarantined_sheets=(),
                sheet_metrics=(),
                drift_alert=False,
            )

        mean_frosts: dict[str, float] = {}
        mean_humidities: dict[str, float] = {}
        mean_scores: dict[str, float] = {}

        for sheet in sheets:
            cnt = fold_state.sheet_counts[sheet]
            mean_frosts[sheet] = (fold_state.sheet_frost_micro[sheet] / MICRO_DRAG_SCALE) / cnt
            mean_humidities[sheet] = (
                fold_state.sheet_humidity_micro[sheet] / MICRO_DRAG_SCALE
            ) / cnt
            mean_scores[sheet] = (fold_state.sheet_score_micro[sheet] / MICRO_DRAG_SCALE) / cnt

        med_frost = float(median(mean_frosts.values()))
        abs_devs = [abs(val - med_frost) for val in mean_frosts.values()]
        mad_frost = float(median(abs_devs))
        spread_limit = med_frost + max(0.75, mad_frost * self._config.outlier_spread_ratio)

        quarantine_reasons: dict[str, str] = {}
        active_logits: dict[str, float] = {}
        all_logits: dict[str, float] = {}

        for sheet in sheets:
            frost_val = mean_frosts[sheet]
            hum_val = mean_humidities[sheet]
            hum_drift = abs(hum_val - self._baseline_humidity)
            if logit_overrides is not None and sheet in logit_overrides:
                raw_logit = float(logit_overrides[sheet])
            else:
                raw_logit = mean_scores[sheet] - 0.5 * frost_val - 0.02 * hum_drift
            all_logits[sheet] = raw_logit

            reason = ""
            if frost_val > self._config.max_frost_index:
                reason = "frost_index_exceeded"
            elif hum_drift > self._config.max_humidity_drift:
                reason = "humidity_drift_exceeded"
            elif len(sheets) >= 3 and frost_val > spread_limit and frost_val > 1.5:
                reason = "frost_outlier_shard"

            if reason:
                quarantine_reasons[sheet] = reason
            else:
                active_logits[sheet] = raw_logit

        active_weights = compute_safe_sheet_weights(
            active_logits,
            temperature=self._config.softmax_temperature,
        )

        metrics_list: list[SheetFrostMetric] = []
        healthy_humidities: list[float] = []
        for sheet in sheets:
            is_q = sheet in quarantine_reasons
            if not is_q:
                healthy_humidities.append(mean_humidities[sheet])
            metrics_list.append(
                SheetFrostMetric(
                    rink_sheet=sheet,
                    sample_count=fold_state.sheet_counts[sheet],
                    mean_frost_index=round(mean_frosts[sheet], 6),
                    mean_humidity_pct=round(mean_humidities[sheet], 6),
                    humidity_drift=round(abs(mean_humidities[sheet] - self._baseline_humidity), 6),
                    raw_logit=round(all_logits[sheet], 6),
                    weight=round(active_weights.get(sheet, 0.0), 10),
                    quarantined=is_q,
                    quarantine_reason=quarantine_reasons.get(sheet, ""),
                )
            )

        if healthy_humidities:
            new_baseline = round(
                0.7 * self._baseline_humidity
                + 0.3 * (sum(healthy_humidities) / len(healthy_humidities)),
                6,
            )
        else:
            new_baseline = self._baseline_humidity

        quarantined_tuple = tuple(sorted(quarantine_reasons.keys()))
        self._active_version = grooming_version
        self._baseline_humidity = new_baseline
        self._quarantined_sheets = quarantined_tuple
        self._history[grooming_version] = _VersionDriftSnapshot(
            grooming_version=grooming_version,
            baseline_humidity_pct=new_baseline,
            quarantined_sheets=quarantined_tuple,
        )

        return FrostDriftReport(
            grooming_version=grooming_version,
            baseline_humidity_pct=new_baseline,
            active_weights=active_weights,
            quarantined_sheets=quarantined_tuple,
            sheet_metrics=tuple(metrics_list),
            drift_alert=len(quarantined_tuple) > 0,
        )

    def rollback_to_generation(self, target_generation: int) -> int:
        """Restore humidity baseline and quarantine state to target_generation fence."""
        if target_generation < 0:
            raise ValueError("target_generation must be non-negative")
        stale = [ver for ver in self._history if ver > target_generation]
        for ver in stale:
            del self._history[ver]

        snap = self._history.get(target_generation)
        if snap is not None:
            self._baseline_humidity = snap.baseline_humidity_pct
            self._quarantined_sheets = snap.quarantined_sheets
        else:
            self._baseline_humidity = self._config.baseline_humidity_pct
            self._quarantined_sheets = ()
        self._active_version = target_generation
        return len(stale)
