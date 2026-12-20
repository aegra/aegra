"""Unit tests for the Battle Training Streamable HTTP MCP example."""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any

from examples.battle_training_mcp.graph import BattleTrainingContext, _resolve_context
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


class BattleTrainingMCPClientTests(unittest.TestCase):
    def test_full_handshake_and_get_ladder_json(self) -> None:
        transport = _FakeTransport(sse=False)

        async def _run() -> tuple[list[MCPToolSpec], dict[str, Any]]:
            async with BattleTrainingMCPClient(transport=transport) as client:
                self.assertTrue(client.initialized)
                self.assertEqual(client.session_id, "sess-test-123")
                tools = await client.list_tools()
                ladder = await client.get_ladder(limit=5)
                return tools, ladder

        tools, ladder = asyncio.run(_run())
        self.assertEqual(
            [c["method"] for c in transport.calls],
            [
                "initialize",
                "notifications/initialized",
                "tools/list",
                "tools/call",
            ],
        )
        self.assertEqual(transport.session_ids, [None, "sess-test-123", "sess-test-123", "sess-test-123"])
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0].name, "get_ladder")
        self.assertIn("content", ladder)

    def test_sse_response_parsing(self) -> None:
        transport = _FakeTransport(sse=True)

        async def _run() -> str | None:
            async with BattleTrainingMCPClient(transport=transport) as client:
                return client.session_id

        self.assertEqual(asyncio.run(_run()), "sess-test-123")

    def test_empty_sse_raises_mcp_error(self) -> None:
        with self.assertRaises(MCPError):
            _parse_mcp_response("event: ping\ndata: [DONE]\n\n", "text/event-stream")

    def test_context_defaults_and_resolution(self) -> None:
        ctx = BattleTrainingContext()
        self.assertEqual(ctx.mcp_url, DEFAULT_MCP_URL)
        self.assertTrue(ctx.enable_mcp)

        class _ExecRuntime:
            def __init__(self) -> None:
                self.context = {"ladder_limit": 3, "enable_mcp": False}

        class _ServerRuntime:
            execution_runtime = _ExecRuntime()

        resolved = _resolve_context(_ServerRuntime())  # type: ignore[arg-type]
        self.assertEqual(resolved.ladder_limit, 3)
        self.assertFalse(resolved.enable_mcp)


if __name__ == "__main__":
    unittest.main()
