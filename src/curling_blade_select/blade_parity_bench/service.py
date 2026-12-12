"""Six-mode ranking parity verification, fault-replay checks, and memory benchmarking."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Any, Mapping, Sequence

from curling_blade_select.blade_cand_intake.contracts import BladeCandidate, IntakeConfig
from curling_blade_select.blade_cand_intake.service import BladeCandidateIntakeService
from curling_blade_select.blade_parity_bench.contracts import (
    BenchReport,
    FaultReplayReport,
    ModeParitySnapshot,
    ParityAuditReport,
)
from curling_blade_select.curl_rank_step.service import CurlRankStepAccumulator
from curling_blade_select.frost_drift_gate.service import FrostDriftGate
from curling_blade_select.pebble_drag_norm.service import PebbleDragNormalizer
from curling_blade_select.rink_epoch_store.service import RinkEpochStore, compute_payload_digest
from curling_blade_select.sheet_shard_fold.contracts import RankingWeights
from curling_blade_select.sheet_shard_fold.service import SheetShardFolder, merge_shard_states

_SHEETS = ("sheet_a", "sheet_b", "sheet_c", "sheet_d")
_BLADE_SKUS = (
    "iceking_42_hrc60",
    "nordic_38_hrc62",
    "kelvin_45_hrc58",
    "granite_40_hrc61",
    "pebblepro_36_hrc63",
)


def generate_curling_candidates(
    count: int = 24,
    seed: int = 1524,
    base_ts: int = 1700000000,
) -> list[dict[str, Any]]:
    """Generate deterministic candidate blade telemetry across multiple curling sheets."""
    rng = random.Random(seed)
    return [
        {
            "rink_sheet": _SHEETS[idx % len(_SHEETS)],
            "blade_sku": _BLADE_SKUS[(idx // len(_SHEETS)) % len(_BLADE_SKUS)],
            "pass_seq": (idx // (len(_SHEETS) * len(_BLADE_SKUS))) + 1,
            "bevel_angle_deg": round(32.0 + rng.uniform(-6.0, 10.0), 4),
            "steel_hardness_hrc": round(58.0 + rng.uniform(-4.0, 6.0), 4),
            "ice_temp_c": round(-4.5 + rng.uniform(-1.5, 1.2), 4),
            "pebble_mm": round(1.8 + rng.uniform(-0.6, 0.9), 4),
            "hog_time_s": round(14.5 + rng.uniform(-1.5, 2.5), 4),
            "measured_ts": base_ts + idx * 5,
            "humidity_pct": round(45.0 + rng.uniform(-4.0, 4.0), 4),
            "frost_index": round(0.6 + rng.uniform(0.0, 0.8), 4),
            "is_padding": False,
            "blade_condition": "ready",
        }
        for idx in range(count)
    ]


class BladeParityBenchService:
    """Runs six-mode parity checks, retraction/rollback fault replays, and benchmarks."""

    def __init__(self, num_shards: int = 4) -> None:
        self._num_shards = num_shards

    def _run_mode(
        self,
        mode: str,
        raw_records: Sequence[BladeCandidate | Mapping[str, Any]],
        weights: RankingWeights,
        top_k: int,
        micro_batch_size: int,
        seed: int,
    ) -> ModeParitySnapshot:
        intake = BladeCandidateIntakeService(IntakeConfig(num_shards=self._num_shards))
        normalizer = PebbleDragNormalizer()
        folder = SheetShardFolder()
        stepper = CurlRankStepAccumulator(initial_weights=weights)
        gate = FrostDriftGate()

        prepared = list(raw_records)
        if mode == "shuffled":
            random.Random(seed).shuffle(prepared)
        elif mode == "padded":
            prepared = intake.build_padded_records(prepared, pad_multiple=4)

        report = intake.ingest(prepared, num_shards=self._num_shards)
        _, normalized = normalizer.fit_transform(report.accepted, generation=0)

        if mode == "single":
            partials = [folder.fold_batch([b], weights, shard_id=b.shard_id, generation=0) for b in normalized]
            merged = merge_shard_states(partials, generation=0)
            for part in partials:
                stepper.stage_fold_state(part, generation=0)
        elif mode == "micro":
            step_sz = max(1, micro_batch_size)
            partials = [
                folder.fold_batch(normalized[i : i + step_sz], weights, shard_id=i, generation=0)
                for i in range(0, len(normalized), step_sz)
            ]
            for part in partials:
                stepper.stage_fold_state(part, generation=0)
            merged = merge_shard_states(partials, generation=0)
        elif mode == "sharded":
            per_shard, merged = folder.fold_by_shards(normalized, weights=weights, generation=0)
            for sid in sorted(per_shard):
                stepper.stage_fold_state(per_shard[sid], generation=0)
        else:
            merged = folder.fold_batch(normalized, weights=weights, shard_id=-1, generation=0)
            stepper.stage_fold_state(merged, generation=0)

        frost = gate.evaluate_fold(merged, grooming_version=0)
        choices = folder.select_top_k(merged, top_k, frost.active_weights, frost.quarantined_sheets)
        step_out = stepper.apply_step(generation=0)
        return ModeParitySnapshot(
            mode=mode,
            accepted_count=len(report.accepted),
            total_score_micro=merged.total_score_micro,
            fold_digest=merged.fold_digest,
            weights_digest=step_out.weights_digest,
            top_k_keys=tuple((c.rink_sheet, c.blade_sku, c.pass_seq, c.score_micro) for c in choices),
        )

    def verify_six_mode_parity(
        self,
        raw_records: Sequence[BladeCandidate | Mapping[str, Any]] | None = None,
        weights: RankingWeights | None = None,
        top_k: int = 5,
        micro_batch_size: int = 4,
        seed: int = 1524,
    ) -> ParityAuditReport:
        """Verify identical digests, totals, weights, and Top-K across all six modes."""
        records = list(raw_records) if raw_records is not None else generate_curling_candidates(24)
        base_w = weights or RankingWeights()
        modes = ("full", "single", "micro", "shuffled", "sharded", "padded")
        snaps = tuple(self._run_mode(m, records, base_w, top_k, micro_batch_size, seed) for m in modes)
        base = snaps[0]
        mismatches = tuple(
            s.mode
            for s in snaps[1:]
            if (s.fold_digest, s.total_score_micro, s.weights_digest, s.top_k_keys)
            != (base.fold_digest, base.total_score_micro, base.weights_digest, base.top_k_keys)
        )
        return ParityAuditReport(
            all_modes_equal=not mismatches,
            baseline_mode=base.mode,
            baseline_fold_digest=base.fold_digest,
            baseline_weights_digest=base.weights_digest,
            snapshots=snaps,
            mismatches=mismatches,
        )

    def run_fault_replay(self, seed: int = 1524) -> FaultReplayReport:
        """Execute six-mode parity, late withdrawal retraction, and rollback fencing audit."""
        records = generate_curling_candidates(count=20, seed=seed)
        parity = self.verify_six_mode_parity(records, top_k=5, micro_batch_size=3, seed=seed)
        intake = BladeCandidateIntakeService(IntakeConfig(num_shards=self._num_shards))
        normalizer, folder, stepper, gate = PebbleDragNormalizer(), SheetShardFolder(), CurlRankStepAccumulator(), FrostDriftGate()
        store = RinkEpochStore(db_path=":memory:")
        try:
            rep = intake.ingest(records)
            _, norm_all = normalizer.fit_transform(rep.accepted, generation=0)
            fold_all = folder.fold_batch(norm_all, weights=stepper.weights, generation=0)
            drop_keys = [rep.accepted[0].canonical_key(), rep.accepted[-1].canonical_key()]
            retracted = folder.retract_blades(fold_all, drop_keys)
            fresh = folder.fold_batch([b for b in norm_all if b.canonical_key() not in set(drop_keys)], stepper.weights, generation=0)
            retraction_ok = (retracted.fold_digest, retracted.total_score_micro) == (fresh.fold_digest, fresh.total_score_micro)

            frost_1 = gate.evaluate_fold(fold_all, grooming_version=1)
            top_1 = folder.select_top_k(fold_all, top_k=5, sheet_weights=frost_1.active_weights)
            stepper.stage_fold_state(fold_all, generation=0)
            step_1 = stepper.apply_step(generation=0)
            d1 = compute_payload_digest({"batch": "b1", "fold": fold_all.fold_digest})
            r1 = store.commit_batch("fault_b1", d1, 0, step_1.weights, fold_all.fold_digest, fold_all.count, top_1)
            rep1 = store.commit_batch("fault_b1", d1, 0, step_1.weights, fold_all.fold_digest, fold_all.count, top_1)
            idem_ok = (not r1.idempotent_replay) and rep1.idempotent_replay and store.current_generation() == 1

            fold_2 = folder.fold_batch(norm_all, weights=step_1.weights, generation=2)
            gate.evaluate_fold(fold_2, grooming_version=2)
            stepper.stage_fold_state(fold_2, generation=1)
            step_2 = stepper.apply_step(generation=1)
            store.commit_batch("fault_b2", compute_payload_digest({"batch": "b2"}), 1, step_2.weights, fold_2.fold_digest, fold_2.count, top_1)
            stepper.stage_fold_state(fold_2, generation=2)

            receipt = store.rollback_to_generation(1)
            normalizer.rollback_to_generation(1)
            folder.rollback_to_generation(1)
            stepper.rollback_to_generation(1, restored_weights=receipt.restored_weights)
            gate.rollback_to_generation(1)
            rollback_ok = (
                store.current_generation() == 1
                and normalizer.current_generation == 1
                and folder.current_generation == 1
                and stepper.current_generation == 1
                and gate.active_version == 1
                and stepper.staged_summary().staged_count == 0
                and stepper.weights == step_1.weights
                and receipt.reverted_commits == 1
            )
        finally:
            store.close()

        return FaultReplayReport(
            passed=parity.all_modes_equal and retraction_ok and rollback_ok and idem_ok,
            six_mode_parity_ok=parity.all_modes_equal,
            retraction_exact_ok=retraction_ok,
            rollback_fencing_ok=rollback_ok,
            idempotent_replay_ok=idem_ok,
            details={
                "baseline_fold_digest": parity.baseline_fold_digest,
                "baseline_weights_digest": parity.baseline_weights_digest,
                "mismatches": list(parity.mismatches),
                "retracted_count": retracted.count,
            },
        )

    def run_memory_benchmark(self, items: int = 240, batches: int = 6, seed: int = 1524) -> BenchReport:
        """Measure throughput, P95 batch latency, and tracemalloc peak memory."""
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive")
        per_batch = max(1, items // batches)
        intake = BladeCandidateIntakeService(IntakeConfig(num_shards=self._num_shards))
        normalizer, folder, stepper, gate = PebbleDragNormalizer(), SheetShardFolder(), CurlRankStepAccumulator(), FrostDriftGate()

        latencies: list[float] = []
        processed = 0
        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            for b_idx in range(batches):
                raw = generate_curling_candidates(per_batch, seed + b_idx, 1700000000 + b_idx * 1000)
                bs = time.perf_counter()
                rep = intake.ingest(raw)
                _, norm = normalizer.fit_transform(rep.accepted, generation=b_idx)
                _, merged = folder.fold_by_shards(norm, weights=stepper.weights, generation=b_idx)
                frost = gate.evaluate_fold(merged, grooming_version=b_idx)
                folder.select_top_k(merged, 5, frost.active_weights, frost.quarantined_sheets)
                stepper.stage_fold_state(merged, generation=b_idx)
                stepper.apply_step(generation=b_idx)
                latencies.append((time.perf_counter() - bs) * 1000.0)
                processed += len(rep.accepted)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        elapsed_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
        s_lat = sorted(latencies)
        p95 = s_lat[min(len(s_lat) - 1, max(0, math.ceil(0.95 * len(s_lat)) - 1))]
        return BenchReport(
            total_items=processed,
            batches=batches,
            elapsed_ms=round(elapsed_ms, 3),
            throughput_items_per_sec=round(processed / (elapsed_ms / 1000.0), 2),
            p95_batch_ms=round(p95, 3),
            peak_memory_kib=round(peak_bytes / 1024.0, 2),
            bytes_per_item=round(peak_bytes / max(1, processed), 2),
        )
