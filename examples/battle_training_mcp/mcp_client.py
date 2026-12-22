"""Keyless Streamable HTTP MCP client for Battle Training (https://api.battle.training/mcp).

Implements the MCP Streamable HTTP lifecycle using Python's standard library:

1. ``initialize`` — negotiates protocol version and captures ``mcp-session-id``.
2. ``notifications/initialized`` — completes the session handshake.
3. ``tools/list`` — discovers all available read-only tools (21 tools).
4. ``tools/call`` — invokes read-only tools such as ``get_ladder``.

No API keys or authentication headers are required.
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

DEFAULT_MCP_URL = "https://api.battle.training/mcp"
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
DEFAULT_CLIENT_INFO = {"name": "aegra-battle-training-example", "version": "0.1.0"}


class MCPError(RuntimeError):
    """Raised when an MCP Streamable HTTP request or JSON-RPC call fails."""


@dataclass(frozen=True)
class MCPToolSpec:
    """Metadata for a single tool discovered via ``tools/list``."""

    name: str
    description: str
    input_schema: dict[str, Any]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MCPToolSpec:
        return cls(
            name=str(payload.get("name", "")),
            description=str(payload.get("description", "")),
            input_schema=dict(payload.get("inputSchema") or {"type": "object", "properties": {}}),
        )


def _extract_sse_events(text: str) -> list[str]:
    """Split an SSE payload into complete event data strings."""
    events: list[str] = []
    data_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.rstrip("\r")
        if stripped == "":
            if data_lines:
                events.append("\n".join(data_lines))
                data_lines = []
            continue
        if stripped.startswith("data:"):
            data_lines.append(stripped[5:].removeprefix(" "))
    if data_lines:
        events.append("\n".join(data_lines))
    return events


def _parse_mcp_response(
    raw_body: str,
    content_type: str,
    *,
    expected_id: int | str | None = None,
) -> dict[str, Any]:
    """Parse either an ``application/json`` body or a ``text/event-stream`` payload."""
    text = raw_body.strip()
    if not text:
        raise MCPError("MCP server returned an empty response body")

    if "text/event-stream" in content_type.lower() or text.startswith(("event:", "data:")):
        matched: dict[str, Any] | None = None
        fallback: dict[str, Any] | None = None
        for event_data in _extract_sse_events(text):
            data_str = event_data.strip()
            if not data_str or data_str == "[DONE]":
                continue
            parsed = json.loads(data_str)
            if not isinstance(parsed, dict):
                continue
            has_outcome = "result" in parsed or "error" in parsed
            if expected_id is not None:
                if parsed.get("id") == expected_id and has_outcome:
                    matched = parsed
                    break
            elif has_outcome:
                fallback = parsed
        chosen = matched if expected_id is not None else fallback
        if chosen is None:
            raise MCPError("Streamable HTTP SSE response contained no matching JSON-RPC payload")
        return chosen

    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise MCPError(f"Expected JSON object from MCP server, got {type(parsed).__name__}")
    if expected_id is not None and parsed.get("id") != expected_id:
        raise MCPError(f"Mismatched JSON-RPC response id: expected {expected_id}, got {parsed.get('id')}")
    return parsed


class BattleTrainingMCPClient:
    """Async Streamable HTTP MCP client for ``https://api.battle.training/mcp``.

    Use as an async context manager inside an Aegra graph factory so the
    handshake runs once per session and tools are discovered cleanly::

        async with BattleTrainingMCPClient() as client:
            tools = await client.list_tools()
            ladder = await client.get_ladder(limit=5)
    """

    def __init__(
        self,
        url: str = DEFAULT_MCP_URL,
        *,
        timeout: float = 20.0,
        protocol_version: str = DEFAULT_PROTOCOL_VERSION,
        transport: Any | None = None,
    ) -> None:
        self.url = url
        self.timeout = timeout
        self.protocol_version = protocol_version
        self._transport = transport
        self._request_id = 0
        self.session_id: str | None = None
        self.server_info: dict[str, Any] = {}
        self.initialized: bool = False

    async def __aenter__(self) -> Self:
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.initialized = False
        self.session_id = None

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def _post_sync(self, payload: dict[str, Any]) -> tuple[int, dict[str, str], str]:
        if self._transport is not None:
            return self._transport(self.url, payload, self.session_id, self.timeout)

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "aegra-battle-training-example/0.1.0",
        }
        if self.session_id:
            headers["mcp-session-id"] = self.session_id

        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                body = resp.read().decode("utf-8", errors="replace")
                return resp.status, resp_headers, body
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise MCPError(f"HTTP {exc.code} from {self.url}: {err_body[:300]}") from exc
        except urllib.error.URLError as exc:
            raise MCPError(f"Network error calling {self.url}: {exc.reason}") from exc

    async def _rpc(self, method: str, params: dict[str, Any] | None = None, *, notify: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notify:
            payload["id"] = self._next_id()
        if params is not None:
            payload["params"] = params

        status, resp_headers, raw_body = await asyncio.to_thread(self._post_sync, payload)
        if status >= 400:
            raise MCPError(f"MCP server returned HTTP {status} for {method}: {raw_body[:300]}")

        session_id = resp_headers.get("mcp-session-id")
        if session_id:
            self.session_id = session_id

        if notify:
            return {}
        if status == 202 or not raw_body.strip():
            raise MCPError(
                f"MCP server returned empty/accepted response (HTTP {status}) for request {method}"
            )

        parsed = _parse_mcp_response(
            raw_body,
            resp_headers.get("content-type", ""),
            expected_id=payload.get("id"),
        )
        if "error" in parsed and parsed["error"] is not None:
            raise MCPError(f"JSON-RPC error in {method}: {parsed['error']}")
        result = parsed.get("result")
        return result if isinstance(result, dict) else {"value": result}

    async def initialize(self) -> dict[str, Any]:
        """Run the MCP ``initialize`` + ``notifications/initialized`` handshake."""
        result = await self._rpc(
            "initialize",
            {
                "protocolVersion": self.protocol_version,
                "capabilities": {},
                "clientInfo": DEFAULT_CLIENT_INFO,
            },
        )
        self.server_info = dict(result.get("serverInfo") or {})
        await self._rpc("notifications/initialized", notify=True)
        self.initialized = True
        return result

    async def list_tools(self, *, max_pages: int = 50) -> list[MCPToolSpec]:
        """Discover all read-only tools exposed by the Battle Training MCP server."""
        if not self.initialized:
            await self.initialize()
        specs: list[MCPToolSpec] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _ in range(max_pages):
            params: dict[str, Any] = {"cursor": cursor} if cursor is not None else {}
            result = await self._rpc("tools/list", params)
            raw_tools = result.get("tools") or []
            specs.extend(MCPToolSpec.from_dict(item) for item in raw_tools if isinstance(item, dict))
            next_cursor = result.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return specs

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke a read-only MCP tool by name and return the structured result."""
        if not self.initialized:
            await self.initialize()
        return await self._rpc("tools/call", {"name": name, "arguments": arguments or {}})

    async def get_ladder(self, limit: int = 10) -> dict[str, Any]:
        """Fetch the current Battle Training leaderboard via the ``get_ladder`` tool."""
        return await self.call_tool("get_ladder", {"limit": limit})
