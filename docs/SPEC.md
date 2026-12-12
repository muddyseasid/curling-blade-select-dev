# Technical Specification: Curling Blade Select

## 1. Data Contracts

### Candidate Telemetry Input
Each candidate blade measurement contains:
- `rink_sheet`: Rink sheet identifier (e.g., `sheet_a` .. `sheet_f`).
- `blade_sku`: Blade model identifier (e.g., `iceking_42_hrc60`).
- `pass_seq`: Integer resurfacing pass sequence number.
- `bevel_angle_deg`: Scraper blade bevel angle in degrees (`10.0..65.0`).
- `steel_hardness_hrc`: Rockwell C steel hardness (`45.0..70.0`).
- `ice_temp_c`: Ice surface temperature in Celsius (`-12.0..-0.5`).
- `pebble_mm`: Pebble droplet diameter in millimeters (`0.2..5.0`).
- `hog_time_s`: Hog-to-hog stone glide time in seconds (`8.0..30.0`).
- `measured_ts`: Measurement timestamp in integer epoch seconds.
- `humidity_pct`: Optional arena relative humidity percentage (`0.0..100.0`).
- `frost_index`: Optional sheet frost buildup index (`>= 0.0`).
- `is_padding`: Boolean flag marking fixed-batch padding slots.
- `blade_condition`: Condition label (`"ready"`, `"nicked"`, `"warped"`).

### Causal and Mask Filtering Rules
- Candidates with `is_padding=True` or `blade_condition != "ready"` are excluded prior to normalization.
- Candidates with non-finite floating-point fields (`NaN`, `+Inf`, `-Inf`) or out-of-range measurements are rejected and tallied in the intake report.
- When `flood_cutoff_ts` is provided, candidates with `measured_ts > flood_cutoff_ts` are excluded to prevent future resurfacing leakage.

## 2. Numerical Precision & Ranking Rules

- **Two-Pass Anchor Scaling**: For each numeric feature, the canonical anchor is selected first, then centered deltas `(x - anchor)` are accumulated in exact `Decimal` precision to compute shift-invariant mean and population standard deviation. Empty batches return neutral zero stats; zero-variance features yield normalized score `0.0`.
- **Fixed-Point Micro-Drag Reduction**: Per-candidate composite scores and feature projections are quantized to `int` units scaled by `10^11`. Shard totals sum strictly as exact Python arbitrary-precision integers.
- **Deterministic Tie-Breaking**: Top-K ranking sorts candidates by `(-score_micro, blade_sku, rink_sheet, pass_seq)`.
- **Late Blade Withdrawal**: Withdrawing a `(rink_sheet, blade_sku, pass_seq)` key subtracts its exact integer contribution from the shard state and records the tombstone in `withdrawn_blades`. Tombstones are applied at the intake boundary *before* the normalization profile is fitted, so the scale profile, fixed-point fold, frost quarantine/sheet weights, Top-K board, and ranking-weight gradient step are all identical to a run in which the withdrawn blade was never received.
- **Withdrawal Recompute Scope**: A withdrawal re-derives the dependency closure of every committed batch whose persisted inputs contain a tombstone, starting from the generation fence immediately before the earliest affected batch. Batches that never contained the withdrawn key and the generation/parent numbering are left untouched. Per-sheet-only edits are unsafe because normalization statistics, the global Top-K ordering, the median/MAD frost outlier test, and the cross-sheet softmax all couple sheets through aggregate state.
- **Out-of-Order Replay**: Re-submitting a committed `batch_key` with the same blade inputs returns the persisted first-issue response (re-joined from normalized ledger rows plus a slim response snapshot) without advancing the generation or consulting live module state. The optimistic generation fence is enforced on replay only when the caller supplies an explicit `expected_generation`.

## 3. Persistence & Concurrency Specification

SQLite database configured with:
- `PRAGMA journal_mode=WAL`
- `PRAGMA synchronous=NORMAL`
- `PRAGMA foreign_keys=ON`

Tables:
- `rink_generations`: Tracks generation number, parent generation, active JSON weights, active digest, and creation timestamp.
- `blade_rank_commits`: Tracks unique `batch_key`, payload SHA-256 digest, generation number, candidate count, Top-K JSON summary, and status (`committed`, `rolled_back`).
- `withdrawn_blades`: Tracks `(batch_key, rink_sheet, blade_sku, pass_seq)` tombstones and generation number.
- `batch_blade_inputs`: Stores the sanitized accepted blade inputs (canonical compact JSON), `top_k`, and `flood_cutoff_ts` so a withdrawal can deterministically replay an affected batch.
- `batch_response_snapshots`: Stores the slim first-issue response fields not held by the normalized commit/generation tables (intake summary, weights digest, frost gate report). Top-K, fold digest, and weights are re-joined on replay to avoid duplicating large blobs.

Concurrency semantics:
- Every write runs inside `BEGIN IMMEDIATE`; first-issue replay inputs and snapshots are written inside the same transaction as the rank commit, so the hot path keeps a single write transaction per batch.
- Optimistic lock validates `expected_generation == current_generation`, raising `GenerationConflictError` on mismatch. Idempotent replays are fence-exempt by default; an explicitly supplied `expected_generation` is also validated on replay.
- Re-submitting an existing `batch_key` with an identical payload digest returns the cached commit (`idempotent_replay=True`) reconstructed from the response snapshot.
- Re-submitting an existing `batch_key` with a different payload digest raises `BatchConflictError`.
- Rolling back to an earlier generation also deletes replay inputs and response snapshots tied to reverted generations, while tombstones at or before the target generation survive so a withdrawn blade can never be re-selected.
- Withdrawing a blade amends the affected committed batches and their generation rows in place (via an atomic in-place ledger update) without creating new generations, then overwrites their response snapshots so subsequent replays return the corrected board.

## 4. Phase-2 Evolution Boundaries

- Cross-node distributed locking beyond single-node SQLite WAL is intentionally deferred to Phase 2.
- Custom blade geometry profiles (hollow-ground vs. flat-ground) can extend `BladeCandidate` without breaking existing `10^11` micro-drag contracts.
