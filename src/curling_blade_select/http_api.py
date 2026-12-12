"""Standard-library ThreadingHTTPServer and socket-free request dispatcher."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from curling_blade_select.blade_parity_bench.service import BladeParityBenchService
from curling_blade_select.curl_rank_step.contracts import StaleGenerationError
from curling_blade_select.frost_drift_gate.contracts import StaleVersionError
from curling_blade_select.pipeline import BladeSelectPipeline
from curling_blade_select.rink_epoch_store.contracts import (
    BatchConflictError,
    GenerationConflictError,
)

ROUTES_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active generation status"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API route catalog"},
    {
        "method": "POST",
        "path": "/api/v1/blades/select",
        "summary": "Score and commit a candidate curling blade micro-batch",
    },
    {
        "method": "GET",
        "path": "/api/v1/blades/state",
        "summary": "Inspect ledger commits, weights, staged gradients, and frost quarantine",
    },
    {
        "method": "POST",
        "path": "/api/v1/blades/rollback",
        "summary": "Atomically roll back grooming generation across ledger and modules",
    },
    {
        "method": "POST",
        "path": "/api/v1/blades/parity",
        "summary": "Execute six-mode numerical parity verification audit",
    },
)


class BladeSelectDispatcher:
    """Framework-free HTTP route dispatcher usable directly in unit tests or via server."""

    def __init__(
        self,
        pipeline: BladeSelectPipeline,
        parity_service: BladeParityBenchService | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._parity = parity_service or BladeParityBenchService()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Route one HTTP request and return (status_code, json_body_dict)."""
        verb = method.upper()
        path = urlparse(raw_path).path

        if verb == "GET" and path == "/healthz":
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "curling_blade_select",
                "generation": self._pipeline.store.current_generation(),
                "journal_mode": self._pipeline.store.journal_mode(),
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTES_CATALOG)}

        if verb == "GET" and path == "/api/v1/blades/state":
            return HTTPStatus.OK, self._pipeline.inspect_state()

        if verb == "POST" and path in (
            "/api/v1/blades/select",
            "/api/v1/blades/rollback",
            "/api/v1/blades/parity",
        ):
            try:
                payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)}

            try:
                if path == "/api/v1/blades/select":
                    return self._handle_select(payload)
                if path == "/api/v1/blades/rollback":
                    return self._handle_rollback(payload)
                return self._handle_parity(payload)
            except (
                BatchConflictError,
                GenerationConflictError,
                StaleGenerationError,
                StaleVersionError,
            ) as exc:
                return HTTPStatus.CONFLICT, {"error": "state_conflict", "detail": str(exc)}
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}

        return HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path, "method": verb}

    def _handle_select(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_key = str(payload.get("batch_key", "")).strip()
        if not batch_key:
            raise ValueError("batch_key is required")
        candidates = payload.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError("candidates must be a JSON list")

        top_k = payload.get("top_k")
        flood_cutoff_ts = payload.get("flood_cutoff_ts")
        expected_gen = payload.get("expected_generation")
        raw_withdrawn = payload.get("withdrawn_keys", [])
        withdrawn_keys = [
            (str(item[0]), str(item[1]), int(item[2])) for item in raw_withdrawn
        ]
        result = self._pipeline.select_batch(
            batch_key=batch_key,
            raw_records=candidates,
            top_k=None if top_k is None else int(top_k),
            flood_cutoff_ts=None if flood_cutoff_ts is None else int(flood_cutoff_ts),
            expected_generation=None if expected_gen is None else int(expected_gen),
            withdrawn_keys=withdrawn_keys,
        )
        return HTTPStatus.OK, result

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "target_generation" not in payload:
            raise ValueError("target_generation is required")
        target = int(payload["target_generation"])
        result = self._pipeline.rollback_generation(target)
        return HTTPStatus.OK, result

    def _handle_parity(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        candidates = payload.get("candidates")
        top_k = int(payload.get("top_k", 5))
        micro_batch_size = int(payload.get("micro_batch_size", 4))
        seed = int(payload.get("seed", 1524))
        report = self._parity.verify_six_mode_parity(
            raw_records=candidates,
            top_k=top_k,
            micro_batch_size=micro_batch_size,
            seed=seed,
        )
        return HTTPStatus.OK, report.to_dict()


def create_http_server(
    host: str,
    port: int,
    pipeline: BladeSelectPipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer wired to BladeSelectDispatcher."""
    dispatcher = BladeSelectDispatcher(pipeline)

    class _RequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, sort_keys=True).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status_code, body = dispatcher.dispatch("GET", self.path)
            self._send_json(status_code, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            status_code, body = dispatcher.dispatch("POST", self.path, raw_body)
            self._send_json(status_code, body)

    return ThreadingHTTPServer((host, port), _RequestHandler)
