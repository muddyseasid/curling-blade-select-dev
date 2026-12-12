"""Command-line interface for demo, bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from curling_blade_select.blade_parity_bench.service import (
    BladeParityBenchService,
    generate_curling_candidates,
)
from curling_blade_select.http_api import create_http_server
from curling_blade_select.pipeline import BladeSelectPipeline


def build_parser() -> argparse.ArgumentParser:
    """Build top-level argparse parser with demo, bench, fault-replay, and serve commands."""
    parser = argparse.ArgumentParser(
        prog="curling_blade_select",
        description="Curling rink ice-scraper blade micro-batch ranking and alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run a multi-sheet curling blade ranking demo")
    demo_cmd.add_argument("--count", type=int, default=24, help="Candidate telemetry rows")
    demo_cmd.add_argument("--top-k", type=int, default=5, help="Top-K blades to return")
    demo_cmd.add_argument("--seed", type=int, default=1524, help="Deterministic RNG seed")
    demo_cmd.add_argument("--db-path", type=str, default=":memory:", help="SQLite database path")

    bench_cmd = sub.add_parser(
        "bench",
        help="Run throughput, P95 latency, and tracemalloc peak memory benchmark",
    )
    bench_cmd.add_argument("--items", type=int, default=240, help="Total candidate records")
    bench_cmd.add_argument("--batches", type=int, default=6, help="Number of micro-batches")
    bench_cmd.add_argument("--seed", type=int, default=1524, help="Deterministic RNG seed")

    replay_cmd = sub.add_parser(
        "fault-replay",
        help="Verify six-mode parity, late withdrawal retraction, and rollback fencing",
    )
    replay_cmd.add_argument("--seed", type=int, default=1524, help="Deterministic RNG seed")

    serve_cmd = sub.add_parser("serve", help="Start the standard-library HTTP API server")
    serve_cmd.add_argument("--host", type=str, default="0.0.0.0", help="Bind host")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_cmd.add_argument(
        "--db-path",
        type=str,
        default=os.environ.get("CURLING_BLADE_DB", ":memory:"),
        help="SQLite WAL database file path or :memory:",
    )

    return parser


def run_demo(
    count: int = 24,
    top_k: int = 5,
    seed: int = 1524,
    db_path: str = ":memory:",
) -> dict[str, object]:
    """Execute end-to-end curling blade ranking demonstration."""
    pipeline = BladeSelectPipeline(db_path=db_path)
    try:
        candidates = generate_curling_candidates(count=count, seed=seed)
        # Inject one frosted outlier sheet to demonstrate quarantine gating cleanly.
        candidates.append(
            {
                "rink_sheet": "sheet_frost_alert",
                "blade_sku": "frost_test_44_hrc59",
                "pass_seq": 1,
                "bevel_angle_deg": 40.0,
                "steel_hardness_hrc": 59.0,
                "ice_temp_c": -3.2,
                "pebble_mm": 2.1,
                "hog_time_s": 16.4,
                "measured_ts": 1700000200,
                "humidity_pct": 88.0,
                "frost_index": 5.4,
                "is_padding": False,
                "blade_condition": "ready",
            }
        )
        result = pipeline.select_batch(
            batch_key=f"demo_seed_{seed}",
            raw_records=candidates,
            top_k=top_k,
        )
        state = pipeline.inspect_state()
        return {
            "command": "demo",
            "selection": result,
            "generation": state["generation"],
            "quarantined_sheets": state["quarantined_sheets"],
        }
    finally:
        pipeline.close()


def run_bench(items: int = 240, batches: int = 6, seed: int = 1524) -> dict[str, object]:
    """Execute linear-memory and latency benchmark."""
    service = BladeParityBenchService()
    report = service.run_memory_benchmark(items=items, batches=batches, seed=seed)
    return {"command": "bench", "metrics": report.to_dict()}


def run_fault_replay(seed: int = 1524) -> tuple[int, dict[str, object]]:
    """Execute six-mode parity, retraction, and rollback fault replay."""
    service = BladeParityBenchService()
    report = service.run_fault_replay(seed=seed)
    exit_code = 0 if report.passed else 1
    return exit_code, {"command": "fault-replay", "report": report.to_dict()}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        output = run_demo(
            count=args.count,
            top_k=args.top_k,
            seed=args.seed,
            db_path=args.db_path,
        )
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if args.command == "bench":
        output = run_bench(items=args.items, batches=args.batches, seed=args.seed)
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        code, output = run_fault_replay(seed=args.seed)
        print(json.dumps(output, indent=2, sort_keys=True))
        return code

    if args.command == "serve":
        pipeline = BladeSelectPipeline(db_path=args.db_path)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            pipeline.close()
        return 0

    parser.print_help(sys.stderr)
    return 2
