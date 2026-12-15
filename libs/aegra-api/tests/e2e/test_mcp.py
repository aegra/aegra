"""E2E tests for the MCP adapter endpoint.

Requires a running server with MCP enabled (default). Tools are assistants.
"""

import json
from typing import Any

import httpx
import pytest

from aegra_api.settings import settings

MCP_HEADERS: dict[str, str] = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}


def _server_url() -> str:
    return settings.app.SERVER_URL or f"http://localhost:{settings.app.PORT}"


def _parse_mcp_response(resp: httpx.Response) -> dict[str, Any]:
    content_type = resp.headers.get("content-type", "")
    if "text/event-stream" in content_type or resp.text.lstrip().startswith("event:") or "data: " in resp.text:
        for line in resp.text.strip().split("\n"):
            if line.startswith("data: "):
                return json.loads(line[6:])
        raise AssertionError(f"No SSE data line found in response: {resp.text!r}")
    return resp.json()


async def _initialize(client: httpx.AsyncClient) -> None:
    resp = await client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "e2e-test", "version": "0.0.1"},
            },
        },
        headers=MCP_HEADERS,
    )
    assert resp.status_code == 200, resp.text


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_mcp_initialize_returns_server_info() -> None:
    async with httpx.AsyncClient(base_url=_server_url(), timeout=10.0, follow_redirects=True) as client:
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "e2e-test", "version": "0.0.1"},
                },
            },
            headers=MCP_HEADERS,
        )

    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
    data = _parse_mcp_response(resp)
    assert data.get("jsonrpc") == "2.0"
    assert data.get("id") == 1
    assert "result" in data, f"Missing 'result' key: {data}"


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_mcp_tools_list_returns_assistant_tools() -> None:
    async with httpx.AsyncClient(base_url=_server_url(), timeout=10.0, follow_redirects=True) as client:
        await _initialize(client)
        tools_resp = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            headers=MCP_HEADERS,
        )

    assert tools_resp.status_code == 200, f"Expected 200, got {tools_resp.status_code}: {tools_resp.text}"
    data = _parse_mcp_response(tools_resp)
    assert "result" in data
    tools = data["result"].get("tools", [])
    assert len(tools) >= 1, f"Expected at least 1 tool, got {len(tools)}"
    assert all("name" in t and "inputSchema" in t for t in tools)


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_mcp_tools_call_runs_assistant() -> None:
    async with httpx.AsyncClient(base_url=_server_url(), timeout=60.0, follow_redirects=True) as client:
        await _initialize(client)
        tools_resp = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            headers=MCP_HEADERS,
        )
        tools = _parse_mcp_response(tools_resp)["result"]["tools"]
        assert tools
        tool_name = tools[0]["name"]

        call_resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": {"messages": [{"role": "user", "content": "ping"}]},
                },
            },
            headers=MCP_HEADERS,
        )

    assert call_resp.status_code == 200, call_resp.text
    data = _parse_mcp_response(call_resp)
    assert "result" in data
    assert "content" in data["result"]
    assert data["result"].get("isError") is False, f"Expected successful tool call, got: {data}"


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_mcp_get_returns_405() -> None:
    async with httpx.AsyncClient(base_url=_server_url(), timeout=10.0, follow_redirects=True) as client:
        resp = await client.get("/mcp")
    assert resp.status_code == 405


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_mcp_endpoint_rejects_invalid_jsonrpc() -> None:
    async with httpx.AsyncClient(base_url=_server_url(), timeout=10.0, follow_redirects=True) as client:
        resp = await client.post("/mcp", json={"invalid": "payload"}, headers=MCP_HEADERS)

    assert resp.status_code in {200, 400}, f"Unexpected status: {resp.status_code}: {resp.text}"


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_mcp_rejects_a_remote_origin_without_cors_config() -> None:
    """The default aegra.json has no cors block, so only loopback origins may call /mcp."""
    ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    async with httpx.AsyncClient(base_url=_server_url(), timeout=10.0) as client:
        remote = await client.post("/mcp", json=ping, headers={"Origin": "https://evil.example", **MCP_HEADERS})
        loopback = await client.post("/mcp", json=ping, headers={"Origin": "http://localhost:6274", **MCP_HEADERS})

    assert remote.status_code == 403, remote.text
    assert loopback.status_code == 200, loopback.text
