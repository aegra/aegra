"""Unit tests for the Battle Training Streamable HTTP MCP example."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from examples.battle_training_mcp.graph import (
    BattleTrainingContext,
    _resolve_context,
    _validate_mcp_url,
)
from examples.battle_training_mcp.mcp_client import (
    DEFAULT_MCP_URL,
    BattleTrainingMCPClient,
    MCPError,
    MCPToolSpec,
    _parse_mcp_response,
)


class _FakeTransport:
    """In-memory Streamable HTTP MCP transport for deterministic unit tests."""

    def __init__(self, *, sse: bool = False) -> None:
        self.sse = sse
        self.calls: list[dict[str, Any]] = []
        self.session_ids: list[str | None] = []

    def __call__(
        self,
        url: str,
        payload: dict[str, Any],
        session_id: str | None,
        timeout: float,
    ) -> tuple[int, dict[str, str], str]:
        del url, timeout
        self.calls.append(payload)
        self.session_ids.append(session_id)
        method = payload["method"]

        if method == "initialize":
            body_obj = {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {
                    "protocolVersion": "2025-03-26",
                    "serverInfo": {"name": "battle-training", "version": "1.0.0"},
                    "capabilities": {"tools": {}},
                },
            }
            headers = {"mcp-session-id": "sess-test-123"}
            if self.sse:
                headers["content-type"] = "text/event-stream"
                return 200, headers, f"event: message\ndata: {json.dumps(body_obj)}\n\n"
            headers["content-type"] = "application/json"
            return 200, headers, json.dumps(body_obj)

        if method == "notifications/initialized":
            return 202, {"content-type": "application/json"}, ""

        if method == "tools/list":
            body_obj = {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {
                    "tools": [
                        {
                            "name": "get_ladder",
                            "description": "Return the current leaderboard.",
                            "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer"}}},
                        }
                    ]
                },
            }
            return 200, {"content-type": "application/json"}, json.dumps(body_obj)

        if method == "tools/call":
            body_obj = {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"entries": [{"rank": 1, "handle": "alpha"}]})}]
                },
            }
            return 200, {"content-type": "application/json"}, json.dumps(body_obj)

        return 404, {"content-type": "application/json"}, json.dumps({"error": "unknown method"})


def test_full_handshake_and_get_ladder_json() -> None:
    transport = _FakeTransport(sse=False)

    async def _run() -> tuple[list[MCPToolSpec], dict[str, Any]]:
        async with BattleTrainingMCPClient(transport=transport) as client:
            assert client.initialized is True
            assert client.session_id == "sess-test-123"
            tools = await client.list_tools()
            ladder = await client.get_ladder(limit=5)
            return tools, ladder

    tools, ladder = asyncio.run(_run())
    assert [c["method"] for c in transport.calls] == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
    ]
    assert transport.session_ids == [None, "sess-test-123", "sess-test-123", "sess-test-123"]
    assert len(tools) == 1
    assert tools[0].name == "get_ladder"
    assert "content" in ladder


def test_sse_response_parsing() -> None:
    transport = _FakeTransport(sse=True)

    async def _run() -> str | None:
        async with BattleTrainingMCPClient(transport=transport) as client:
            return client.session_id

    assert asyncio.run(_run()) == "sess-test-123"


def test_empty_sse_raises_mcp_error() -> None:
    with pytest.raises(MCPError):
        _parse_mcp_response("event: ping\ndata: [DONE]\n\n", "text/event-stream")


def test_context_defaults_and_resolution() -> None:
    ctx = BattleTrainingContext()
    assert ctx.mcp_url == DEFAULT_MCP_URL
    assert ctx.enable_mcp is True

    class _ExecRuntime:
        def __init__(self) -> None:
            self.context = {"ladder_limit": 3, "enable_mcp": False}

    class _ServerRuntime:
        execution_runtime = _ExecRuntime()

    resolved = _resolve_context(_ServerRuntime())  # type: ignore[arg-type]
    assert resolved.ladder_limit == 3
    assert resolved.enable_mcp is False


def test_validate_mcp_url_blocks_ssrf() -> None:
    assert _validate_mcp_url(DEFAULT_MCP_URL) == DEFAULT_MCP_URL
    for bad_url in (
        "http://api.battle.training/mcp",
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8080/mcp",
        "https://evil.example/mcp",
    ):
        with pytest.raises(ValueError, match="Unsupported mcp_url"):
            _validate_mcp_url(bad_url)


def test_graph_loads_as_standalone_aegra_module() -> None:
    """Verify Aegra file-path loading (aegra_graphs.<name>) without package context."""
    graph_path = Path(__file__).with_name("graph.py")
    spec = importlib.util.spec_from_file_location("aegra_graphs.battle_training_mcp", graph_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    assert hasattr(mod, "graph")
    assert mod.BattleTrainingContext().mcp_url == DEFAULT_MCP_URL


def test_sse_multiline_event_and_matching_id() -> None:
    sse_payload = (
        'event: message\n'
        'data: {"jsonrpc":"2.0","id":7,\n'
        'data: "result":{"tools":[{"name":"get_ladder"}]}}\n\n'
        'event: message\n'
        'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{"progress":1}}\n\n'
    )
    parsed = _parse_mcp_response(sse_payload, "text/event-stream", expected_id=7)
    assert parsed["id"] == 7
    assert parsed["result"]["tools"][0]["name"] == "get_ladder"


def test_request_rejects_empty_202_response() -> None:
    def _empty_202(url: str, payload: dict[str, Any], session_id: str | None, timeout: float) -> tuple[int, dict[str, str], str]:
        del url, payload, session_id, timeout
        return 202, {"content-type": "application/json"}, ""

    async def _run() -> None:
        client = BattleTrainingMCPClient(transport=_empty_202)
        await client.initialize()

    with pytest.raises(MCPError, match="empty/accepted response"):
        asyncio.run(_run())


def test_list_tools_follows_next_cursor() -> None:
    def _paginated(url: str, payload: dict[str, Any], session_id: str | None, timeout: float) -> tuple[int, dict[str, str], str]:
        del url, session_id, timeout
        method = payload["method"]
        if method == "initialize":
            return 200, {"content-type": "application/json"}, json.dumps({"jsonrpc": "2.0", "id": payload["id"], "result": {"serverInfo": {"name": "mock"}}})
        if method == "notifications/initialized":
            return 202, {}, ""
        if method == "tools/list":
            cursor = (payload.get("params") or {}).get("cursor")
            if cursor is None:
                return 200, {"content-type": "application/json"}, json.dumps({"jsonrpc": "2.0", "id": payload["id"], "result": {"tools": [{"name": "get_ladder"}], "nextCursor": "p2"}})
            return 200, {"content-type": "application/json"}, json.dumps({"jsonrpc": "2.0", "id": payload["id"], "result": {"tools": [{"name": "get_status"}]}})
        raise AssertionError(f"Unexpected method {method}")

    async def _run() -> list[str]:
        async with BattleTrainingMCPClient(transport=_paginated) as client:
            return [t.name for t in await client.list_tools()]

    assert asyncio.run(_run()) == ["get_ladder", "get_status"]
