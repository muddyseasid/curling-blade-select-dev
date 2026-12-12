> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Curling Blade Select

Curling rink pebble ice-scraper blade micro-batch sharded ranking and numerical alignment engine built exclusively with the Python 3.11 standard library.

The service scores candidate ice-scraper blades across multiple curling sheets based on blade bevel angle, steel hardness (HRC), ice surface temperature, pebble droplet diameter, and hog-to-hog stone glide timing. It enforces deterministic ranking parity across single-item, micro-batch, full-batch, shuffled, sharded, and padded execution modes while persisting grooming generations in SQLite WAL storage.

## Quick Start (Local Python 3.11)

Run the full unit test suite directly with Python 3.11 (no external packages needed):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is available in your local environment:

```bash
PYTHONPATH=src pytest -q
```

Run the built-in CLI workflows:

```bash
# Run an end-to-end multi-sheet blade selection demo
PYTHONPATH=src python3 -m curling_blade_select demo --top-k 5

# Run linear-memory scaling and latency benchmark
PYTHONPATH=src python3 -m curling_blade_select bench --items 240 --batches 6

# Verify six-mode ranking parity, withdrawal retraction, and generation rollback
PYTHONPATH=src python3 -m curling_blade_select fault-replay

# Start the local HTTP API service
PYTHONPATH=src python3 -m curling_blade_select serve --host 127.0.0.1 --port 8000
```

## Architecture and Modules

All runtime components live under `src/curling_blade_select/` as isolated subpackages connected in a strict directed acyclic graph:

| Subpackage | Responsibility |
| --- | --- |
| `blade_cand_intake` | Sanitizes candidate blade telemetry, filters nicked/padding slots and non-finite readings, enforces causal flood-session cutoffs, and assigns deterministic `(rink_sheet, blade_sku, pass_seq)` shards. |
| `pebble_drag_norm` | Performs two-pass sample-anchor shift-invariant feature scaling for pebble drag and curl swing with empty-sheet and zero-variance guards. |
| `sheet_shard_fold` | Accumulates feature scores in `10^11` micro-drag fixed-point integers across shards with deterministic tie-breaking Top-K ranking and late-blade retraction. |
| `curl_rank_step` | Runs warm-restart coordinate-clipped micro-batch ranking-weight gradient updates with generation fencing and rollback buffer cleanup. |
| `frost_drift_gate` | Monitors cross-batch arena humidity frost drift, computes overflow/underflow-safe max-shifted exponential sheet weights, quarantines frosted outlier shards, and fences grooming versions. |
| `rink_epoch_store` | Persists `rink_generations`, `blade_rank_commits`, and `withdrawn_blades` in SQLite WAL using `BEGIN IMMEDIATE` optimistic locks, idempotent batch keys, retraction, and rollback. |
| `blade_parity_bench` | Executes six-mode ranking parity verification, retraction/rollback fault replay, and `tracemalloc` linear-memory benchmarks. |

Top-level entry points:
- `pipeline.py`: End-to-end grooming pipeline coordinating intake, scaling, sharded reduction, ranking gradient steps, frost gating, ledger persistence, and atomic cross-module rollback.
- `http_api.py`: Standard-library `ThreadingHTTPServer` and testable request dispatcher.
- `cli.py` and `__main__.py`: Command-line interface for `demo`, `bench`, `fault-replay`, and `serve`.

## HTTP API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/healthz` | Liveness and storage generation summary. |
| `GET` | `/routes` | Lists registered HTTP routes and methods. |
| `POST` | `/api/v1/blades/select` | Submits a candidate blade micro-batch with idempotency key and returns ranked Top-K blades. |
| `GET` | `/api/v1/blades/state` | Inspects current grooming generation, active ranking weights, quarantined sheets, and commit ledger. |
| `POST` | `/api/v1/blades/rollback` | Rolls back the ledger to a prior grooming generation and atomically resets downstream module state. |
| `POST` | `/api/v1/blades/parity` | Runs six-mode numerical parity verification over a provided or default candidate batch. |

## Configuration and Phase-2 Roadmap

Default runtime parameters are stored in `config/defaults.json` and can be overridden via CLI flags or environment variables such as `CURLING_BLADE_DB`.

Planned Phase-2 extensions (documented in `docs/DESIGN.md` and `docs/SPEC.md`):
1. Multi-arena federated sheet weight synchronization over gRPC/HTTP snapshots.
2. Ice-technician wear-curve telemetry ingestion for dynamic blade edge degradation forecasting.
3. Read-replica WAL snapshot export for offline tournament replay analytics.

## Optional Container Deployment

To run the HTTP API in an isolated container mapped to host port `18593`:

```bash
docker compose up -d --build
```

Verify the running service:

```bash
curl -s http://127.0.0.1:18593/healthz
curl -s http://127.0.0.1:18593/routes
```
