"""Pure-stdlib newline-delimited JSON-RPC 2.0 stdio MCP server for Cuendillar.

Zero external dependencies (no mcp, chromadb, fastembed, or torch required).
All diagnostics go strictly to stderr; stdout carries only newline-delimited JSON-RPC responses.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Optional

from . import __version__
from .engine import CuendillarEngine
from .models import DEFAULT_MIN_SCORE, DEFAULT_TOP_K, MAX_CONTENT_CHARS, parse_iso_to_ts

SUPPORTED_PROTOCOL = "2024-11-05"

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "cuendillar_remember",
        "description": "Store a durable fact, decision, or event in Cuendillar ultra-lightweight long-term memory (zero LLM/ONNX).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "maxLength": MAX_CONTENT_CHARS},
                "summary": {"type": "string"},
                "category": {"type": "string", "default": "general"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "session_id": {"type": "string", "default": ""},
            },
            "required": ["content"],
        },
    },
    {
        "name": "cuendillar_recall",
        "description": "Ultra-fast (<10ms) hybrid int8-vector + SQLite FTS5 long-term memory search across months and years.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": DEFAULT_TOP_K},
                "category": {"type": "string"},
                "date_from": {"type": "string"},
                "date_to": {"type": "string"},
                "min_score": {"type": "number", "default": DEFAULT_MIN_SCORE},
                "include_archived": {"type": "boolean", "default": False},
            },
            "required": ["query"],
        },
    },
    {
        "name": "cuendillar_archive",
        "description": "Soft-archive an outdated memory by ID in Cuendillar (idempotent).",
        "inputSchema": {
            "type": "object",
            "properties": {"memory_id": {"type": "string"}},
            "required": ["memory_id"],
        },
    },
    {
        "name": "cuendillar_stats",
        "description": "Return Cuendillar catalog counts, slab generation, C99 SSE2 status, and disk usage.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _err(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _ok(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _call_tool(eng: CuendillarEngine, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "cuendillar_remember":
        content = str(arguments.get("content") or "")
        out = eng.remember(
            content,
            summary=arguments.get("summary"),
            category=str(arguments.get("category") or "general"),
            tags=arguments.get("tags"),
            session_id=str(arguments.get("session_id") or ""),
        )
        return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "isError": False}

    if name == "cuendillar_recall":
        query = str(arguments.get("query") or "")
        top_k = DEFAULT_TOP_K if arguments.get("top_k") is None else int(arguments["top_k"])
        min_score = DEFAULT_MIN_SCORE if arguments.get("min_score") is None else float(arguments["min_score"])
        date_from = arguments.get("date_from")
        date_to = arguments.get("date_to")
        for key, val in (("date_from", date_from), ("date_to", date_to)):
            if val:
                parse_iso_to_ts(str(val))
        hits = eng.recall(
            query,
            top_k=top_k,
            min_score=min_score,
            category=arguments.get("category"),
            date_from=date_from,
            date_to=date_to,
            include_archived=bool(arguments.get("include_archived", False)),
            hybrid=True,
        )
        results = [{**h.record.to_public(), "score": round(h.score, 4), "source": h.source} for h in hits]
        return {
            "content": [{"type": "text", "text": json.dumps({"count": len(results), "results": results}, ensure_ascii=False)}],
            "isError": False,
        }

    if name == "cuendillar_archive":
        mid = str(arguments.get("memory_id") or "")
        out = eng.archive(mid)
        return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "isError": False}

    if name == "cuendillar_stats":
        return {"content": [{"type": "text", "text": json.dumps(eng.stats(), ensure_ascii=False)}], "isError": False}

    raise KeyError(f"unknown tool: {name}")


def handle_message(eng: CuendillarEngine, msg: dict[str, Any]) -> Optional[dict[str, Any]]:
    method = msg.get("method")
    req_id = msg.get("id")
    is_notification = "id" not in msg

    if method == "initialize":
        params = msg.get("params") or {}
        client_ver = str(params.get("protocolVersion") or SUPPORTED_PROTOCOL)
        return _ok(
            req_id,
            {
                "protocolVersion": client_ver,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "cuendillar_memory", "version": __version__},
                "instructions": (
                    "Cuendillar ultra-lightweight long-term memory (C99 SSE2 int8 + SQLite FTS5, zero LLM/ONNX). "
                    "Use cuendillar_recall, cuendillar_remember, cuendillar_archive, and cuendillar_stats."
                ),
            },
        )

    if method in ("notifications/initialized", "notifications/cancelled"):
        return None

    if is_notification:
        return None

    if method == "ping":
        return _ok(req_id, {})

    if method == "tools/list":
        return _ok(req_id, {"tools": TOOLS_SPEC})

    if method == "tools/call":
        params = msg.get("params") or {}
        name = str(params.get("name") or "")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            return _err(req_id, -32602, "arguments must be an object")
        try:
            return _ok(req_id, _call_tool(eng, name, arguments))
        except KeyError as exc:
            return _err(req_id, -32602, str(exc))
        except ValueError as exc:
            return _ok(req_id, {"content": [{"type": "text", "text": json.dumps({"error": str(exc)})}], "isError": True})

    return _err(req_id, -32601, f"Method not found: {method}")


def main() -> int:
    with CuendillarEngine() as eng:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                sys.stdout.write(json.dumps(_err(None, -32700, f"Parse error: {exc}")) + "\n")
                sys.stdout.flush()
                continue
            if not isinstance(msg, dict):
                sys.stdout.write(json.dumps(_err(None, -32600, "Invalid Request")) + "\n")
                sys.stdout.flush()
                continue
            try:
                resp = handle_message(eng, msg)
            except Exception as exc:  # pragma: no cover - defensive stdio guard
                sys.stderr.write(f"cuendillar_mcp error: {exc}\n")
                sys.stderr.flush()
                resp = _err(msg.get("id"), -32603, f"Internal error: {exc}") if "id" in msg else None
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
