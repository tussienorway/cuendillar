"""TDD tests for zero-dependency CLI and pure-stdlib newline-delimited JSON-RPC MCP server."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LEX_PATH = ROOT / "data" / "cuendillar_lex_no_en.bin"


class TestCuendillarCliAndMcp(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = pathlib.Path(self._tmp.name)
        self.env = {
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "CUENDILLAR_DATA_DIR": str(self.data_dir),
            "CUENDILLAR_LEXICON": str(LEX_PATH),
        }

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cli_remember_recall_archive_status_json(self) -> None:
        def run_cli(*args: str) -> dict:
            proc = subprocess.run(
                [sys.executable, "-m", "cuendillar.cli", *args],
                env=self.env,
                capture_output=True,
                text=True,
                check=True,
            )
            return json.loads(proc.stdout)

        rem = run_cli("remember", "--json", "--category", "home", "--tags", "garasje,kode", "--", "Garasjeporten har kode 1234.")
        self.assertEqual(rem["action"], "stored")
        mid = rem["id"]

        rec = run_cli("recall", "--json", "--top-k", "3", "kode garasjeport")
        self.assertGreaterEqual(rec["count"], 1)
        self.assertEqual(rec["results"][0]["id"], mid)

        st = run_cli("status", "--json")
        self.assertEqual(st["active"], 1)
        self.assertTrue(st["sync_ok"])

        arc = run_cli("archive", "--json", mid)
        self.assertTrue(arc["archived"])

    def test_stdlib_mcp_stdio_newline_jsonrpc_lifecycle(self) -> None:
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},  # notification: MUST produce no response
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "cuendillar_remember", "arguments": {"content": "Varmepumpen i stua fikk nytt filter før vinteren.", "category": "home", "tags": ["varmepumpe"]}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "cuendillar_recall", "arguments": {"query": "varmepumpe filter stua", "top_k": 3}}},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "cuendillar_stats", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 7, "method": "unknown/method"},
        ]
        stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "cuendillar.mcp_server"],
            input=stdin_payload,
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        # Every stdout line must be valid JSON-RPC (zero stray log lines on stdout!)
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 7, f"Expected 7 responses (notification produces none), got {len(lines)}: {lines}")
        resps = {json.loads(ln)["id"]: json.loads(ln) for ln in lines}

        self.assertEqual(resps[1]["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(resps[2]["result"], {})
        tool_names = [t["name"] for t in resps[3]["result"]["tools"]]
        self.assertEqual(set(tool_names), {"cuendillar_remember", "cuendillar_recall", "cuendillar_archive", "cuendillar_stats"})

        rem_payload = json.loads(resps[4]["result"]["content"][0]["text"])
        self.assertEqual(rem_payload["action"], "stored")

        rec_payload = json.loads(resps[5]["result"]["content"][0]["text"])
        self.assertEqual(rec_payload["count"], 1)
        self.assertEqual(rec_payload["results"][0]["id"], rem_payload["id"])

        stats_payload = json.loads(resps[6]["result"]["content"][0]["text"])
        self.assertEqual(stats_payload["active"], 1)

        self.assertEqual(resps[7]["error"]["code"], -32601)


if __name__ == "__main__":
    unittest.main()
