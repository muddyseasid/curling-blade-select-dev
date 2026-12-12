"""Sanitization, causal flood-cutoff filtering, and deterministic blade sharding."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

from curling_blade_select.blade_cand_intake.contracts import (
    BladeCandidate,
    IntakeConfig,
    IntakeReport,
    RejectedCandidate,
)

_READY_CONDITION = "ready"


def compute_shard_id(rink_sheet: str, blade_sku: str, pass_seq: int, num_shards: int) -> int:
    """Compute a deterministic shard index from canonical blade identity fields."""
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    digest = hashlib.sha256(f"{rink_sheet}|{blade_sku}|{pass_seq}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % num_shards


def _coerce_float(raw: Any) -> float:
    if raw is None or isinstance(raw, bool):
        return float("nan")
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float("nan")


def _coerce_int(raw: Any, default: int = -1) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _extract_raw_dict(item: BladeCandidate | Mapping[str, Any]) -> dict[str, Any]:
    return item.to_dict() if isinstance(item, BladeCandidate) else dict(item)


class BladeCandidateIntakeService:
    """Filters, validates, deduplicates, and shards curling scraper blade candidates."""

    def __init__(self, config: IntakeConfig | None = None) -> None:
        self._config = config or IntakeConfig()

    @property
    def config(self) -> IntakeConfig:
        """Return active intake validation configuration."""
        return self._config

    def _check_bounds(self, cand: BladeCandidate) -> str | None:
        cfg = self._config
        if not cfg.enforce_physical_bounds:
            return None
        ranges = (
            (cand.bevel_angle_deg, cfg.min_bevel_deg, cfg.max_bevel_deg, "bevel_out_of_range"),
            (cand.steel_hardness_hrc, cfg.min_hardness_hrc, cfg.max_hardness_hrc, "hardness_out_of_range"),
            (cand.ice_temp_c, cfg.min_ice_temp_c, cfg.max_ice_temp_c, "ice_temp_out_of_range"),
            (cand.pebble_mm, cfg.min_pebble_mm, cfg.max_pebble_mm, "pebble_out_of_range"),
            (cand.hog_time_s, cfg.min_hog_time_s, cfg.max_hog_time_s, "hog_time_out_of_range"),
            (cand.humidity_pct, cfg.min_humidity_pct, cfg.max_humidity_pct, "humidity_out_of_range"),
            (cand.frost_index, cfg.min_frost_index, cfg.max_frost_index, "frost_out_of_range"),
        )
        for val, lo, hi, reason in ranges:
            if not (lo <= val <= hi):
                return reason
        return None

    def ingest(
        self,
        raw_records: Sequence[BladeCandidate | Mapping[str, Any]],
        flood_cutoff_ts: int | None = None,
        num_shards: int | None = None,
    ) -> IntakeReport:
        """Sanitize raw records, apply causal and mask filters, and assign canonical shards."""
        shards = self._config.num_shards if num_shards is None else num_shards
        if shards <= 0:
            raise ValueError("num_shards must be positive")

        staged: list[BladeCandidate] = []
        rejected: list[RejectedCandidate] = []
        masked = non_finite = causal = out_of_range = 0

        for item in raw_records:
            raw = _extract_raw_dict(item)
            sheet = str(raw.get("rink_sheet", "")).strip()
            sku = str(raw.get("blade_sku", "")).strip()
            pass_seq = _coerce_int(raw.get("pass_seq"), default=-1)
            is_pad = bool(raw.get("is_padding", False))
            cond = str(raw.get("blade_condition", _READY_CONDITION)).strip().lower()

            if is_pad or cond != _READY_CONDITION:
                masked += 1
                reason = "padding_slot" if is_pad else f"masked_condition:{cond}"
                rejected.append(RejectedCandidate(sheet, sku, pass_seq, reason))
                continue
            if not sheet or not sku or pass_seq < 0:
                out_of_range += 1
                rejected.append(RejectedCandidate(sheet, sku, pass_seq, "invalid_key"))
                continue

            vals = (
                _coerce_float(raw.get("bevel_angle_deg")),
                _coerce_float(raw.get("steel_hardness_hrc")),
                _coerce_float(raw.get("ice_temp_c")),
                _coerce_float(raw.get("pebble_mm")),
                _coerce_float(raw.get("hog_time_s")),
                _coerce_float(raw.get("humidity_pct", 45.0)),
                _coerce_float(raw.get("frost_index", 0.5)),
            )
            measured_ts = _coerce_int(raw.get("measured_ts"), default=-1)
            if not all(math.isfinite(v) for v in vals) or measured_ts < 0:
                non_finite += 1
                rejected.append(RejectedCandidate(sheet, sku, pass_seq, "non_finite_or_bad_ts"))
                continue
            if flood_cutoff_ts is not None and measured_ts > flood_cutoff_ts:
                causal += 1
                rejected.append(RejectedCandidate(sheet, sku, pass_seq, "future_flood_session"))
                continue

            cand = BladeCandidate(
                rink_sheet=sheet,
                blade_sku=sku,
                pass_seq=pass_seq,
                bevel_angle_deg=vals[0],
                steel_hardness_hrc=vals[1],
                ice_temp_c=vals[2],
                pebble_mm=vals[3],
                hog_time_s=vals[4],
                measured_ts=measured_ts,
                humidity_pct=vals[5],
                frost_index=vals[6],
                shard_id=compute_shard_id(sheet, sku, pass_seq, shards),
            )
            bound_err = self._check_bounds(cand)
            if bound_err is not None:
                out_of_range += 1
                rejected.append(RejectedCandidate(sheet, sku, pass_seq, bound_err))
                continue
            staged.append(cand)

        staged.sort(
            key=lambda c: (
                c.canonical_key(),
                c.measured_ts,
                c.bevel_angle_deg,
                c.steel_hardness_hrc,
                c.ice_temp_c,
                c.pebble_mm,
                c.hog_time_s,
            )
        )
        accepted: list[BladeCandidate] = []
        seen: set[tuple[str, str, int]] = set()
        dups = 0
        shard_counts = {idx: 0 for idx in range(shards)}
        for cand in staged:
            key = cand.canonical_key()
            if key in seen:
                dups += 1
                rejected.append(RejectedCandidate(cand.rink_sheet, cand.blade_sku, cand.pass_seq, "duplicate"))
                continue
            seen.add(key)
            accepted.append(cand)
            shard_counts[cand.shard_id] = shard_counts.get(cand.shard_id, 0) + 1

        rejected.sort(key=lambda r: (r.rink_sheet, r.blade_sku, r.pass_seq, r.reason))
        return IntakeReport(
            accepted=tuple(accepted),
            rejected=tuple(rejected),
            masked_count=masked,
            non_finite_count=non_finite,
            causal_dropped_count=causal,
            out_of_range_count=out_of_range,
            duplicate_dropped_count=dups,
            shard_counts=shard_counts,
        )

    def partition_by_shard(
        self,
        candidates: Sequence[BladeCandidate],
    ) -> dict[int, tuple[BladeCandidate, ...]]:
        """Group sanitized candidates into sorted tuples keyed by deterministic shard ID."""
        grouped: dict[int, list[BladeCandidate]] = {}
        for cand in sorted(candidates, key=lambda c: c.canonical_key()):
            grouped.setdefault(cand.shard_id, []).append(cand)
        return {sid: tuple(items) for sid, items in sorted(grouped.items())}

    def build_padded_records(
        self,
        candidates: Sequence[BladeCandidate | Mapping[str, Any]],
        pad_multiple: int = 4,
    ) -> list[dict[str, Any]]:
        """Append masked padding and nicked sentinel slots to test mask isolation."""
        if pad_multiple <= 0:
            raise ValueError("pad_multiple must be positive")
        records = [_extract_raw_dict(item) for item in candidates]
        needed = (pad_multiple - (len(records) % pad_multiple)) % pad_multiple or pad_multiple
        for idx in range(needed):
            records.append(
                {
                    "rink_sheet": "sheet_pad",
                    "blade_sku": f"pad_slot_{idx}",
                    "pass_seq": 9000 + idx,
                    "bevel_angle_deg": 999.0 if idx % 2 == 0 else float("nan"),
                    "steel_hardness_hrc": -500.0,
                    "ice_temp_c": 120.0,
                    "pebble_mm": 0.0,
                    "hog_time_s": float("inf"),
                    "measured_ts": 0,
                    "humidity_pct": 100.0,
                    "frost_index": 99.0,
                    "is_padding": idx % 2 == 0,
                    "blade_condition": "ready" if idx % 2 == 0 else "nicked",
                }
            )
        return records
