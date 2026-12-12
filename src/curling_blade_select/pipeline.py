"""End-to-end curling ice-scraper blade ranking pipeline and rollback coordinator."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

from curling_blade_select.blade_cand_intake.contracts import BladeCandidate, IntakeConfig
from curling_blade_select.blade_cand_intake.service import BladeCandidateIntakeService
from curling_blade_select.curl_rank_step.contracts import RankStepConfig
from curling_blade_select.curl_rank_step.service import CurlRankStepAccumulator
from curling_blade_select.frost_drift_gate.contracts import FrostGateConfig
from curling_blade_select.frost_drift_gate.service import FrostDriftGate
from curling_blade_select.pebble_drag_norm.contracts import NormConfig
from curling_blade_select.pebble_drag_norm.service import PebbleDragNormalizer
from curling_blade_select.rink_epoch_store.service import RinkEpochStore, compute_payload_digest
from curling_blade_select.sheet_shard_fold.contracts import RankingWeights
from curling_blade_select.sheet_shard_fold.service import SheetShardFolder


def load_default_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load default JSON configuration from config/defaults.json if present."""
    path = Path(config_path) if config_path is not None else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


class BladeSelectPipeline:
    """Coordinates intake, scaling, sharded reduction, ranking steps, frost gate, and WAL store."""

    def __init__(self, db_path: str = ":memory:", config: Mapping[str, Any] | None = None) -> None:
        cfg = dict(config) if config is not None else load_default_config()
        intake_cfg, norm_cfg = cfg.get("intake", {}), cfg.get("normalization", {})
        step_cfg, frost_cfg = cfg.get("ranking_step", {}), cfg.get("frost_gate", {})
        storage_cfg = cfg.get("storage", {})
        init_w = RankingWeights.from_dict(step_cfg.get("initial_weights", {}))
        self._default_top_k = int(cfg.get("default_top_k", 5))
        self._num_shards = int(cfg.get("default_shards", 4))
        self._lock = threading.RLock()

        self.intake = BladeCandidateIntakeService(
            IntakeConfig(
                num_shards=self._num_shards,
                min_bevel_deg=float(intake_cfg.get("min_bevel_deg", 10.0)),
                max_bevel_deg=float(intake_cfg.get("max_bevel_deg", 65.0)),
                min_hardness_hrc=float(intake_cfg.get("min_hardness_hrc", 45.0)),
                max_hardness_hrc=float(intake_cfg.get("max_hardness_hrc", 70.0)),
                min_ice_temp_c=float(intake_cfg.get("min_ice_temp_c", -12.0)),
                max_ice_temp_c=float(intake_cfg.get("max_ice_temp_c", -0.5)),
                min_pebble_mm=float(intake_cfg.get("min_pebble_mm", 0.2)),
                max_pebble_mm=float(intake_cfg.get("max_pebble_mm", 5.0)),
                min_hog_time_s=float(intake_cfg.get("min_hog_time_s", 8.0)),
                max_hog_time_s=float(intake_cfg.get("max_hog_time_s", 30.0)),
            )
        )
        self.normalizer = PebbleDragNormalizer(NormConfig(min_std_floor=float(norm_cfg.get("min_std_floor", 1e-12))))
        self.folder = SheetShardFolder(generation=0)
        self.stepper = CurlRankStepAccumulator(
            initial_weights=init_w,
            config=RankStepConfig(
                base_learning_rate=float(step_cfg.get("base_learning_rate", 0.08)),
                min_learning_rate=float(step_cfg.get("min_learning_rate", 0.01)),
                restart_period=int(step_cfg.get("restart_period", 4)),
                coordinate_clip=float(step_cfg.get("coordinate_clip", 0.35)),
            ),
        )
        self.frost_gate = FrostDriftGate(
            FrostGateConfig(
                max_frost_index=float(frost_cfg.get("max_frost_index", 3.5)),
                max_humidity_drift=float(frost_cfg.get("max_humidity_drift", 18.0)),
                softmax_temperature=float(frost_cfg.get("softmax_temperature", 1.0)),
            )
        )
        self.store = RinkEpochStore(db_path=db_path, initial_weights=init_w, busy_timeout_ms=int(storage_cfg.get("busy_timeout_ms", 5000)))
        self._sync_from_store()

    def _sync_from_store(self) -> None:
        gen = self.store.current_generation()
        rec = self.store.get_generation(gen)
        if gen > 0 and rec is not None:
            self.normalizer.rollback_to_generation(gen)
            self.folder.rollback_to_generation(gen)
            self.stepper.rollback_to_generation(gen, restored_weights=rec.weights)
            self.frost_gate.rollback_to_generation(gen)

    def close(self) -> None:
        """Close backing SQLite WAL connection."""
        with self._lock:
            self.store.close()

    def select_batch(
        self,
        batch_key: str,
        raw_records: Sequence[BladeCandidate | Mapping[str, Any]],
        top_k: int | None = None,
        flood_cutoff_ts: int | None = None,
        expected_generation: int | None = None,
        withdrawn_keys: Sequence[tuple[str, str, int]] = (),
    ) -> dict[str, Any]:
        """Run full blade ranking workflow and commit deterministically to WAL store."""
        with self._lock:
            k = self._default_top_k if top_k is None else int(top_k)
            cur_gen = self.store.current_generation()
            exp_gen = cur_gen if expected_generation is None else int(expected_generation)
            intake_rep = self.intake.ingest(raw_records, flood_cutoff_ts=flood_cutoff_ts, num_shards=self._num_shards)
            payload_digest = compute_payload_digest(
                {
                    "batch_key": batch_key,
                    "top_k": k,
                    "flood_cutoff_ts": flood_cutoff_ts,
                    "accepted": [item.to_dict() for item in intake_rep.accepted],
                    "withdrawn": [list(key) for key in sorted(set(withdrawn_keys))],
                }
            )
            commits_map = {c.batch_key: c for c in self.store.list_commits(include_rolled_back=False)}
            if batch_key in commits_map:
                prior = commits_map[batch_key]
                res = self.store.commit_batch(batch_key, payload_digest, exp_gen, self.stepper.weights, prior.fold_digest, prior.candidate_count, ())
                return {
                    "batch_key": batch_key,
                    "generation": res.commit.generation,
                    "idempotent_replay": res.idempotent_replay,
                    "fold_digest": res.commit.fold_digest,
                    "weights": res.generation_record.weights.to_dict(),
                    "top_k": list(res.commit.top_k_items),
                    "intake": intake_rep.summary_dict(),
                    "frost_gate": {
                        "quarantined_sheets": list(self.frost_gate.quarantined_sheets),
                        "baseline_humidity_pct": self.frost_gate.baseline_humidity_pct,
                    },
                }

            target_gen = cur_gen + 1
            saved_weights = self.stepper.weights
            try:
                _, normalized = self.normalizer.fit_transform(intake_rep.accepted, generation=target_gen)
                _, merged = self.folder.fold_by_shards(normalized, weights=saved_weights, generation=target_gen)
                all_withdrawn = set(self.store.list_withdrawn_keys(max_generation=cur_gen)) | set(withdrawn_keys)
                if all_withdrawn:
                    merged = self.folder.retract_blades(merged, sorted(all_withdrawn))
                frost_rep = self.frost_gate.evaluate_fold(merged, grooming_version=target_gen)
                top_choices = self.folder.select_top_k(merged, k, frost_rep.active_weights, frost_rep.quarantined_sheets)
                self.stepper.clear_staged()
                self.stepper.stage_fold_state(merged, generation=cur_gen)
                step_out = self.stepper.apply_step(generation=cur_gen)
                res = self.store.commit_batch(batch_key, payload_digest, exp_gen, step_out.weights, merged.fold_digest, merged.count, top_choices)
            except Exception:
                self.normalizer.rollback_to_generation(cur_gen)
                self.folder.rollback_to_generation(cur_gen)
                self.stepper.rollback_to_generation(cur_gen, restored_weights=saved_weights)
                self.frost_gate.rollback_to_generation(cur_gen)
                raise

            if withdrawn_keys:
                self.store.record_withdrawal(batch_key, withdrawn_keys, expected_generation=res.commit.generation)
            return {
                "batch_key": batch_key,
                "generation": res.commit.generation,
                "idempotent_replay": res.idempotent_replay,
                "fold_digest": merged.fold_digest,
                "weights": step_out.weights.to_dict(),
                "weights_digest": step_out.weights_digest,
                "top_k": [choice.to_dict() for choice in top_choices],
                "intake": intake_rep.summary_dict(),
                "frost_gate": frost_rep.to_dict(),
            }

    def withdraw_blades(
        self,
        batch_key: str,
        withdrawn_keys: Sequence[tuple[str, str, int]],
        reason: str = "late_blade_retraction",
    ) -> dict[str, Any]:
        """Record late blade withdrawals and retract them from active shard state."""
        with self._lock:
            cur_gen = self.store.current_generation()
            inserted = self.store.record_withdrawal(batch_key, withdrawn_keys, cur_gen, reason=reason)
            digest = ""
            if self.folder.active_state is not None:
                digest = self.folder.retract_blades(self.folder.active_state, withdrawn_keys).fold_digest
            return {
                "generation": cur_gen,
                "withdrawn_inserted": inserted,
                "total_withdrawn": len(self.store.list_withdrawn_keys()),
                "active_fold_digest": digest,
            }

    def rollback_generation(self, target_generation: int) -> dict[str, Any]:
        """Atomically roll back ledger and fence all downstream stateful modules."""
        with self._lock:
            receipt = self.store.rollback_to_generation(target_generation)
            return {
                "receipt": receipt.to_dict(),
                "fenced_modules": {
                    "pebble_drag_norm_dropped": self.normalizer.rollback_to_generation(target_generation),
                    "sheet_shard_fold_dropped": self.folder.rollback_to_generation(target_generation),
                    "curl_rank_step_dropped": self.stepper.rollback_to_generation(target_generation, receipt.restored_weights),
                    "frost_drift_gate_dropped": self.frost_gate.rollback_to_generation(target_generation),
                },
                "active_generation": self.store.current_generation(),
            }

    def inspect_state(self) -> dict[str, Any]:
        """Return complete observability snapshot across persistence and runtime modules."""
        with self._lock:
            commits = [item.to_dict() for item in self.store.list_commits()]
            return {
                "generation": self.store.current_generation(),
                "journal_mode": self.store.journal_mode(),
                "weights": self.stepper.weights.to_dict(),
                "staged_gradients": self.stepper.staged_summary().to_dict(),
                "baseline_humidity_pct": self.frost_gate.baseline_humidity_pct,
                "quarantined_sheets": list(self.frost_gate.quarantined_sheets),
                "withdrawn_count": len(self.store.list_withdrawn_keys()),
                "commit_count": len(commits),
                "commits": commits,
            }
