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
- **Late Blade Withdrawal**: Withdrawing a `(rink_sheet, blade_sku, pass_seq)` key subtracts its exact integer contribution from the shard state and records the tombstone in `withdrawn_blades`.

## 3. Persistence & Concurrency Specification

SQLite database configured with:
- `PRAGMA journal_mode=WAL`
- `PRAGMA synchronous=NORMAL`
- `PRAGMA foreign_keys=ON`

Tables:
- `rink_generations`: Tracks generation number, parent generation, active JSON weights, active digest, and creation timestamp.
- `blade_rank_commits`: Tracks unique `batch_key`, payload SHA-256 digest, generation number, candidate count, Top-K JSON summary, and status (`committed`, `rolled_back`).
- `withdrawn_blades`: Tracks `(batch_key, rink_sheet, blade_sku, pass_seq)` tombstones and generation number.

Concurrency semantics:
- Every write runs inside `BEGIN IMMEDIATE`.
- Optimistic lock validates `expected_generation == current_generation`, raising `GenerationConflictError` on mismatch.
- Re-submitting an existing `batch_key` with an identical payload digest returns the cached commit (`idempotent_replay=True`).
- Re-submitting an existing `batch_key` with a different payload digest raises `BatchConflictError`.

## 4. Phase-2 Evolution Boundaries

- Cross-node distributed locking beyond single-node SQLite WAL is intentionally deferred to Phase 2.
- Custom blade geometry profiles (hollow-ground vs. flat-ground) can extend `BladeCandidate` without breaking existing `10^11` micro-drag contracts.
