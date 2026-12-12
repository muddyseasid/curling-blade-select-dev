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
from curling_blade_select.rink_epoch_store.service import (
    RinkEpochStore,
    compute_encoded_payload_digest,
    compute_payload_digest,
)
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

    def _build_response(
        self,
        *,
        batch_key: str,
        generation: int,
        idempotent_replay: bool,
        fold_digest: str,
        step_out_weights: Any,
        weights_digest: str,
        top_choices: Sequence[Any],
        intake_summary: dict[str, Any],
        frost_rep: Any,
    ) -> dict[str, Any]:
        """Assemble the canonical selection response shared by first issue and replays."""
        return {
            "batch_key": batch_key,
            "generation": generation,
            "idempotent_replay": idempotent_replay,
            "fold_digest": fold_digest,
            "weights": step_out_weights.to_dict(),
            "weights_digest": weights_digest,
            "top_k": [choice.to_dict() for choice in top_choices],
            "intake": intake_summary,
            "frost_gate": frost_rep.to_dict(),
        }

    def _compute_selection(
        self,
        accepted_records: Sequence[Mapping[str, Any]],
        top_k: int,
        flood_cutoff_ts: int | None,
        tombstone_keys: set[tuple[str, str, int]],
        fence_generation: int | None = None,
        pre_ingested: Any = None,
    ) -> dict[str, Any]:
        """Run normalization -> fold -> retract -> frost -> top-k -> weight step.

        Tombstone blades are removed at the intake boundary, before normalization is
        fitted, so every derived artifact (scale profile, fixed-point fold, frost
        quarantine/weights, Top-K board, gradient weights) is identical to a world in
        which the withdrawn blades were never received. When no tombstone applies and a
        pre-ingested report is supplied, the (already validated) intake is reused to keep
        the no-withdrawal hot path at the baseline's single-ingest cost.
        """
        cur_gen = self.store.current_generation() if fence_generation is None else fence_generation
        target_gen = cur_gen + 1
        if not tombstone_keys and pre_ingested is not None:
            intake_rep = pre_ingested
        else:
            surviving = [
                dict(item)
                for item in accepted_records
                if (str(item["rink_sheet"]), str(item["blade_sku"]), int(item["pass_seq"]))
                not in tombstone_keys
            ]
            intake_rep = self.intake.ingest(
                surviving, flood_cutoff_ts=flood_cutoff_ts, num_shards=self._num_shards
            )
        saved_weights = self.stepper.weights
        try:
            _, normalized = self.normalizer.fit_transform(intake_rep.accepted, generation=target_gen)
            _, merged = self.folder.fold_by_shards(normalized, weights=saved_weights, generation=target_gen)
            # Defense-in-depth: any tombstone still present (e.g. replayed legacy inputs)
            # is removed by exact integer subtraction before ranking and gradient steps.
            if tombstone_keys:
                merged = self.folder.retract_blades(merged, sorted(tombstone_keys))
            frost_rep = self.frost_gate.evaluate_fold(merged, grooming_version=target_gen)
            top_choices = self.folder.select_top_k(merged, top_k, frost_rep.active_weights, frost_rep.quarantined_sheets)
            self.stepper.clear_staged()
            self.stepper.stage_fold_state(merged, generation=cur_gen)
            step_out = self.stepper.apply_step(generation=cur_gen)
        except Exception:
            self.normalizer.rollback_to_generation(cur_gen)
            self.folder.rollback_to_generation(cur_gen)
            self.stepper.rollback_to_generation(cur_gen, restored_weights=saved_weights)
            self.frost_gate.rollback_to_generation(cur_gen)
            raise
        return {
            "merged": merged,
            "frost_rep": frost_rep,
            "top_choices": top_choices,
            "step_out": step_out,
            "intake_rep": intake_rep,
        }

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
            explicit_fence = expected_generation is not None
            exp_gen = cur_gen if expected_generation is None else int(expected_generation)
            intake_rep = self.intake.ingest(raw_records, flood_cutoff_ts=flood_cutoff_ts, num_shards=self._num_shards)
            requested_withdrawn = sorted(set(withdrawn_keys))
            all_tombstones = set(self.store.list_withdrawn_keys(max_generation=cur_gen)) | set(requested_withdrawn)
            accepted_dicts = [item.to_dict() for item in intake_rep.accepted]
            # Idempotency identity is the blade inputs plus selection parameters; the
            # withdrawn list is intentionally excluded because tombstones are persisted
            # separately and applied globally, so a replay need not restate them to return
            # the same (corrected) first-issue result. The accepted list is encoded once
            # and embedded in the canonical payload string to avoid a second serialization.
            accepted_json = json.dumps(accepted_dicts, sort_keys=True, separators=(",", ":"))
            payload_encoded = (
                '{"accepted":' + accepted_json
                + ',"batch_key":' + json.dumps(batch_key, separators=(",", ":"))
                + ',"flood_cutoff_ts":'
                + ("null" if flood_cutoff_ts is None else json.dumps(flood_cutoff_ts))
                + ',"top_k":' + str(k)
                + "}"
            )
            payload_digest = compute_encoded_payload_digest(payload_encoded)
            del payload_encoded
            commits_map = {c.batch_key: c for c in self.store.list_commits(include_rolled_back=False)}
            if batch_key in commits_map:
                # The store enforces payload-digest idempotency/conflict and the
                # optimistic generation fence; the response must be the exact first-issue
                # snapshot regardless of current live runtime state (out-of-order replay).
                res = self.store.commit_batch(
                    batch_key,
                    payload_digest,
                    exp_gen,
                    self.stepper.weights,
                    commits_map[batch_key].fold_digest,
                    commits_map[batch_key].candidate_count,
                    (),
                    enforce_replay_fence=explicit_fence,
                )
                snapshot = self.store.get_response_snapshot(batch_key)
                if snapshot is not None:
                    # Re-join normalized ledger rows so the replayed response is byte-for-byte
                    # the first-issue shape without duplicating large Top-K/weight blobs.
                    return {
                        "batch_key": batch_key,
                        "generation": res.commit.generation,
                        "idempotent_replay": True,
                        "fold_digest": res.commit.fold_digest,
                        "weights": res.generation_record.weights.to_dict(),
                        "weights_digest": snapshot["weights_digest"],
                        "top_k": list(res.commit.top_k_items),
                        "intake": snapshot["intake"],
                        "frost_gate": snapshot["frost_gate"],
                    }
                # Legacy fallback (ledger written before snapshot persistence existed).
                legacy_frost = {
                    "quarantined_sheets": list(self.frost_gate.quarantined_sheets),
                    "baseline_humidity_pct": self.frost_gate.baseline_humidity_pct,
                }
                return {
                    "batch_key": batch_key,
                    "generation": res.commit.generation,
                    "idempotent_replay": True,
                    "fold_digest": res.commit.fold_digest,
                    "weights": res.generation_record.weights.to_dict(),
                    "weights_digest": compute_payload_digest(res.generation_record.weights.to_dict()),
                    "top_k": list(res.commit.top_k_items),
                    "intake": intake_rep.summary_dict(),
                    "frost_gate": legacy_frost,
                }

            computed = self._compute_selection(
                accepted_records=accepted_dicts,
                top_k=k,
                flood_cutoff_ts=flood_cutoff_ts,
                tombstone_keys=all_tombstones,
                pre_ingested=None if all_tombstones else intake_rep,
            )
            merged = computed["merged"]
            frost_rep = computed["frost_rep"]
            top_choices = computed["top_choices"]
            step_out = computed["step_out"]
            intake_summary = computed["intake_rep"].summary_dict()
            res = self.store.commit_batch(
                batch_key,
                payload_digest,
                exp_gen,
                step_out.weights,
                merged.fold_digest,
                merged.count,
                top_choices,
                replay_artifacts={
                    "accepted_json": accepted_json,
                    "top_k": k,
                    "flood_cutoff_ts": flood_cutoff_ts,
                    "intake": intake_summary,
                    "weights_digest": step_out.weights_digest,
                    "frost_gate": frost_rep.to_dict(),
                },
            )
            response = self._build_response(
                batch_key=batch_key,
                generation=res.commit.generation,
                idempotent_replay=False,
                fold_digest=merged.fold_digest,
                step_out_weights=step_out.weights,
                weights_digest=step_out.weights_digest,
                top_choices=top_choices,
                intake_summary=intake_summary,
                frost_rep=frost_rep,
            )

            if requested_withdrawn:
                self.store.record_withdrawal(batch_key, requested_withdrawn, expected_generation=res.commit.generation)
            return response

    def _determine_recompute_scope(
        self,
        withdrawn_keys: Sequence[tuple[str, str, int]],
        affected_batch_keys: Sequence[str],
    ) -> dict[str, Any]:
        """Decide which ranking artifacts must change when blades are withdrawn.

        The scope is derived from the data dependency graph rather than chosen
        per-sheet: normalization statistics, the global Top-K ranking, cross-sheet
        frost quarantine (median/MAD outlier test and softmax), and the gradient
        weight step all consume aggregate state that a withdrawn blade contributed to.
        Therefore editing only the blade's home sheet can leave a stale board, while
        recomputing unaffected batches would perturb unrelated blade swaps.
        """
        committed = {c.batch_key: c for c in self.store.list_commits(include_rolled_back=True)}
        affected_generations = sorted(
            {committed[key].generation for key in affected_batch_keys if key in committed}
        )
        return {
            "basis": (
                "withdrawal changes globally coupled aggregates; scope is the dependency "
                "closure of the affected batches, not a per-sheet edit"
            ),
            "withdrawn_keys": [list(key) for key in sorted(set(withdrawn_keys))],
            "affected_batch_keys": list(affected_batch_keys),
            "affected_generations": affected_generations,
            "recomputed_artifacts": [
                "normalization_scale_profiles",
                "fixed_point_shard_folds",
                "frost_quarantine_and_sheet_weights",
                "top_k_board",
                "ranking_weight_gradient_step",
            ],
            "untouched_artifacts": [
                "commits_of_unaffected_batches",
                "generation_numbering_and_parent_chain",
                "unrelated_sheet_swaps",
            ],
        }

    def withdraw_blades(
        self,
        batch_key: str,
        withdrawn_keys: Sequence[tuple[str, str, int]],
        reason: str = "late_blade_retraction",
    ) -> dict[str, Any]:
        """Record late blade withdrawals and deterministically re-derive the board chain.

        Tombstones are persisted first, then every committed batch at or after the
        earliest batch whose inputs contain a withdrawn key is replayed from the
        generation fence immediately before it. The replay uses the same selection
        entry as first issue, so the resulting board, frost gate, and weights equal a
        run in which the blades were never received, while generations and unrelated
        batches stay stable.
        """
        with self._lock:
            keys = sorted(set(withdrawn_keys))
            cur_gen = self.store.current_generation()
            inserted = self.store.record_withdrawal(batch_key, keys, cur_gen, reason=reason)
            if not keys or (inserted == 0 and not self.store.list_withdrawn_keys()):
                digest = self.folder.active_state.fold_digest if self.folder.active_state is not None else ""
                return {
                    "generation": cur_gen,
                    "withdrawn_inserted": inserted,
                    "total_withdrawn": len(self.store.list_withdrawn_keys()),
                    "active_fold_digest": digest,
                    "recompute_scope": self._determine_recompute_scope(keys, ()),
                }

            all_commits = self.store.list_commits(include_rolled_back=False)
            commit_by_key = {c.batch_key: c for c in all_commits}
            if batch_key not in commit_by_key:
                raise KeyError(f"Committed batch {batch_key!r} not found")
            withdraw_gen = commit_by_key[batch_key].generation

            # Find every committed batch whose persisted inputs contain a tombstone.
            affected: list[str] = []
            for commit in all_commits:
                inputs = self.store.get_batch_inputs(commit.batch_key)
                if inputs is None:
                    raise KeyError(
                        f"Persisted inputs for batch {commit.batch_key!r} are missing; "
                        "cannot deterministically replay withdrawal"
                    )
                input_keys = {
                    (str(item["rink_sheet"]), str(item["blade_sku"]), int(item["pass_seq"]))
                    for item in inputs["accepted"]
                }
                if input_keys.intersection(keys):
                    affected.append(commit.batch_key)
            if not affected:
                affected = [batch_key]
            earliest_gen = min(commit_by_key[key].generation for key in affected)
            fence_gen = earliest_gen - 1

            # Reset all stateful modules to the fence so the replay reproduces first issue.
            fence_rec = self.store.get_generation(fence_gen)
            fence_weights = fence_rec.weights if fence_rec is not None else self.stepper.weights
            self.normalizer.rollback_to_generation(fence_gen)
            self.folder.rollback_to_generation(fence_gen)
            self.stepper.rollback_to_generation(fence_gen, restored_weights=fence_weights)
            self.frost_gate.rollback_to_generation(fence_gen)

            tombstones = set(self.store.list_withdrawn_keys())
            replayed: list[dict[str, Any]] = []
            for commit in all_commits:
                if commit.generation < earliest_gen:
                    continue
                inputs = self.store.get_batch_inputs(commit.batch_key)
                computed = self._compute_selection(
                    accepted_records=inputs["accepted"],
                    top_k=inputs["top_k"],
                    flood_cutoff_ts=inputs["flood_cutoff_ts"],
                    tombstone_keys=tombstones,
                    fence_generation=commit.generation - 1,
                )
                amended = self.store.amend_committed_batch(
                    batch_key=commit.batch_key,
                    weights=computed["step_out"].weights,
                    fold_digest=computed["merged"].fold_digest,
                    candidate_count=computed["merged"].count,
                    top_k_choices=computed["top_choices"],
                    generation=commit.generation,
                )
                snapshot = self._build_response(
                    batch_key=commit.batch_key,
                    generation=amended.generation,
                    idempotent_replay=False,
                    fold_digest=computed["merged"].fold_digest,
                    step_out_weights=computed["step_out"].weights,
                    weights_digest=computed["step_out"].weights_digest,
                    top_choices=computed["top_choices"],
                    intake_summary=computed["intake_rep"].summary_dict(),
                    frost_rep=computed["frost_rep"],
                )
                self.store.save_response_snapshot(commit.batch_key, amended.generation, False, snapshot)
                replayed.append(
                    {
                        "batch_key": commit.batch_key,
                        "generation": amended.generation,
                        "fold_digest": computed["merged"].fold_digest,
                        "top_k_keys": [
                            [t.rink_sheet, t.blade_sku, t.pass_seq] for t in computed["top_choices"]
                        ],
                    }
                )

            digest = self.folder.active_state.fold_digest if self.folder.active_state is not None else ""
            return {
                "generation": cur_gen,
                "withdrawn_inserted": inserted,
                "total_withdrawn": len(self.store.list_withdrawn_keys()),
                "active_fold_digest": digest,
                "withdraw_target_generation": withdraw_gen,
                "replay_fence_generation": fence_gen,
                "replayed_batches": replayed,
                "recompute_scope": self._determine_recompute_scope(keys, affected),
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
