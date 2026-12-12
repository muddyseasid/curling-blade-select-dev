# Architecture Design: Curling Blade Select

## 1. Domain Problem

In championship curling, ice technicians pebble each sheet with warm water droplets before shaving the top of the droplets with precision scraper blades. Blade selection depends on bevel angle, steel hardness, ice surface temperature, pebble droplet size, and measured hog-to-hog stone glide time.

Candidate blade telemetry arrives across multiple rink sheets in uneven micro-batches, shuffled shard deliveries, or padded fixed-width slots. If scoring depends on batch boundaries, arrival order, sensor baseline offsets, or unmasked padding slots, different worker partitions recommend incompatible blades for the same ice condition.

## 2. Module Dependency Graph

The codebase is organized into seven physically isolated subpackages with a strict DAG:

1. `blade_cand_intake`: Leaf module. Validates raw blade records, drops non-finite readings and nicked/padding slots, enforces causal flood-session cutoffs, and assigns deterministic shard IDs from `(rink_sheet, blade_sku, pass_seq)`.
2. `pebble_drag_norm`: Depends on `blade_cand_intake.contracts`. Computes anchor-centered two-pass scaling per metric so large baseline offsets do not degrade precision, with safe handling for empty sheets and zero-variance metrics.
3. `sheet_shard_fold`: Depends on `blade_cand_intake.contracts` and `pebble_drag_norm.contracts`. Converts per-candidate scores and feature projections into fixed-point integer micro-drag units (`10^11`) for exact associative reduction across shards, deterministic tie-breaking Top-K ranking, and exact late-blade subtraction.
4. `curl_rank_step`: Depends on `sheet_shard_fold.contracts`. Accumulates fixed-point micro-batch ranking gradients, applies coordinate-wise clipping and periodic warm-restart step decay, fences updates by grooming generation, and discards staged buffers on rollback.
5. `frost_drift_gate`: Depends on `pebble_drag_norm.contracts` and `sheet_shard_fold.contracts`. Tracks arena humidity frost buildup across batches, computes max-shifted exponential sheet weights immune to extreme logit overflow/underflow, quarantines frosted outlier sheets, and fences state by grooming version.
6. `rink_epoch_store`: Depends on `sheet_shard_fold.contracts` and `curl_rank_step.contracts`. Persists `rink_generations`, `blade_rank_commits`, and `withdrawn_blades` in SQLite WAL with `BEGIN IMMEDIATE` optimistic generation locks, idempotent batch-key replay/conflict checks, late withdrawal recording, and atomic generation rollback.
7. `blade_parity_bench`: Depends on all six domain modules. Verifies six-mode parity, runs rollback and withdrawal fault-replay checks, and measures `tracemalloc` peak memory scaling.

## 3. Numerical and Concurrency Invariants

- **Exact Associative Aggregation**: Scaling normalized feature scores into `10^11` integer micro-drag units and reducing in canonical key order ensures identical Top-K rankings and digest hashes across single-item, micro-batch, full-batch, shuffled, sharded, and padded execution.
- **Anchor-Centered Scaling**: Computing sample-minimum anchors before accumulating shifted deltas preserves variance and z-score accuracy even when sensor baselines are shifted by `10^9`.
- **Safe Sheet Weighting**: Subtracting the maximum sheet logit prior to exponentiation prevents overflow on extreme positive logits and avoids zero-sum division on extreme negative logits.
- **Cross-Module Rollback Fencing**: Rolling back `rink_epoch_store` to an earlier grooming generation atomically restores weights and generation fences across `pebble_drag_norm`, `sheet_shard_fold`, `curl_rank_step`, and `frost_drift_gate`, wiping any staged gradients or post-target drift records.
- **Never-Received Withdrawal Equivalence**: Tombstones are removed at the intake boundary before normalization is fitted, and a late withdrawal replays the affected batch chain through the same selection entry as first issue. The re-derived normalization profile, fixed-point fold, frost quarantine/softmax weights, Top-K board, and gradient weights therefore equal a run that never received the withdrawn blades. The recompute scope is the dependency closure of the batches containing the tombstone; unrelated batches and the generation parent chain are preserved.
- **Bounded Replay Footprint**: Replay inputs and a slim response snapshot are persisted in the same WAL transaction as the rank commit, with the accepted blade list serialized once. Top-K and weight blobs stay normalized in the ledger tables and are re-joined on replay, keeping full-load latency and `tracemalloc` peak memory at baseline parity.

## 4. Phase-2 Extension Hooks

1. **Federated Multi-Arena Sync**: `RinkEpochStore` can expose a read-only generation snapshot export method for cross-venue weight replication without altering the core SQLite WAL schema.
2. **Blade Edge Wear Telemetry**: `BladeCandidate` reserves an optional metadata extension point for blade sharpening cycles and cumulative linear meters shaved.
3. **Async Sheet Telemetry Streaming**: `BladeSelectPipeline.select_batch` is stateless per batch key once persisted, allowing a future asynchronous queue consumer to invoke it directly.
