"""Unit tests for HTTP dispatcher, ephemeral-port HTTP server, and CLI subcommands."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib.request import urlopen

from curling_blade_select.blade_parity_bench import generate_curling_candidates
from curling_blade_select.cli import main as cli_main
from curling_blade_select.http_api import BladeSelectDispatcher, create_http_server
from curling_blade_select.pipeline import BladeSelectPipeline


class TestApiAndCli(unittest.TestCase):
    """Tests socket-free HTTP dispatch, ephemeral HTTP smoke check, and CLI commands."""

    def test_dispatcher_healthz_and_routes_catalog(self) -> None:
        pipe = BladeSelectPipeline(db_path=":memory:")
        try:
            disp = BladeSelectDispatcher(pipe)
            code, health = disp.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["generation"], 0)

            code_r, routes = disp.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/v1/blades/select", paths)
            self.assertIn("/api/v1/blades/state", paths)
            self.assertIn("/api/v1/blades/rollback", paths)
            self.assertIn("/api/v1/blades/parity", paths)
        finally:
            pipe.close()

    def test_dispatcher_select_state_conflict_and_rollback_lifecycle(self) -> None:
        pipe = BladeSelectPipeline(db_path=":memory:")
        try:
            disp = BladeSelectDispatcher(pipe)
            cands = generate_curling_candidates(count=12, seed=101)
            body = json.dumps({"batch_key": "http_b1", "candidates": cands, "top_k": 3}).encode()

            code_1, res_1 = disp.dispatch("POST", "/api/v1/blades/select", body)
            self.assertEqual(code_1, 200)
            self.assertEqual(res_1["generation"], 1)
            self.assertFalse(res_1["idempotent_replay"])
            self.assertEqual(len(res_1["top_k"]), 3)

            # Same batch_key + identical payload -> idempotent replay.
            code_rep, res_rep = disp.dispatch("POST", "/api/v1/blades/select", body)
            self.assertEqual(code_rep, 200)
            self.assertTrue(res_rep["idempotent_replay"])

            # Same batch_key + modified payload -> 409 conflict.
            bad_body = json.dumps(
                {"batch_key": "http_b1", "candidates": cands[:6], "top_k": 3}
            ).encode()
            code_conf, _ = disp.dispatch("POST", "/api/v1/blades/select", bad_body)
            self.assertEqual(code_conf, 409)

            code_st, state = disp.dispatch("GET", "/api/v1/blades/state")
            self.assertEqual(code_st, 200)
            self.assertEqual(state["generation"], 1)

            rb_body = json.dumps({"target_generation": 0}).encode()
            code_rb, rb_res = disp.dispatch("POST", "/api/v1/blades/rollback", rb_body)
            self.assertEqual(code_rb, 200)
            self.assertEqual(rb_res["active_generation"], 0)
        finally:
            pipe.close()

    def test_dispatcher_parity_endpoint_and_error_handling(self) -> None:
        pipe = BladeSelectPipeline(db_path=":memory:")
        try:
            disp = BladeSelectDispatcher(pipe)
            code, parity = disp.dispatch("POST", "/api/v1/blades/parity", b'{"top_k": 4}')
            self.assertEqual(code, 200)
            self.assertTrue(parity["all_modes_equal"])

            code_bad, _ = disp.dispatch("POST", "/api/v1/blades/select", b"{not-json")
            self.assertEqual(code_bad, 400)

            code_404, _ = disp.dispatch("GET", "/unknown/endpoint")
            self.assertEqual(code_404, 404)
        finally:
            pipe.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        pipe = BladeSelectPipeline(db_path=":memory:")
        server = create_http_server("127.0.0.1", 0, pipe)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            pipe.close()

    def test_cli_demo_command_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["demo", "--count", "16", "--top-k", "4"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "demo")
        self.assertEqual(len(data["selection"]["top_k"]), 4)
        self.assertIn("sheet_frost_alert", data["quarantined_sheets"])

    def test_cli_bench_command_reports_metrics(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["bench", "--items", "60", "--batches", "3"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "bench")
        self.assertEqual(data["metrics"]["total_items"], 60)
        self.assertGreater(data["metrics"]["peak_memory_kib"], 0.0)

    def test_cli_fault_replay_command_passes(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["fault-replay", "--seed", "1524"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "fault-replay")
        self.assertTrue(data["report"]["passed"])


if __name__ == "__main__":
    unittest.main()
