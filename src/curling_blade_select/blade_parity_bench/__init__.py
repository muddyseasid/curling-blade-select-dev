"""Six-mode ranking parity verifier, rollback fault-replay, and tracemalloc benchmark."""

from curling_blade_select.blade_parity_bench.contracts import (
    BenchReport,
    FaultReplayReport,
    ModeParitySnapshot,
    ParityAuditReport,
)
from curling_blade_select.blade_parity_bench.service import (
    BladeParityBenchService,
    generate_curling_candidates,
)

__all__ = [
    "BenchReport",
    "BladeParityBenchService",
    "FaultReplayReport",
    "ModeParitySnapshot",
    "ParityAuditReport",
    "generate_curling_candidates",
]
