"""Integration tests for the MCP endpoint."""

import json
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from importlib.metadata import version
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from langgraph_sdk import Auth
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

from aegra_api.adapters.mcp_adapter import mount_mcp
from aegra_api.core import auth_handlers
from aegra_api.core.route_merger import mcp_lifespan
from aegra_api.models.assistants import Assistant
from aegra_api.models.auth import User
from aegra_api.services.assistant_service import AssistantService

try:
    import httpx2
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client
except ImportError:
    if not version("mcp").startswith("1."):
        raise

MCP_HEADERS: dict[str, str] = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}

_INIT_PARAMS: dict[str, Any] = {
    "protocolVersion": "2024-11-05",
    "capabilities": {},
    "clientInfo": {"name": "test", "version": "0.0.1"},
}


def _make_mcp_app(*, cors_config: dict[str, Any] | None = None) -> FastAPI:
    app = FastAPI(lifespan=mcp_lifespan)
    mount_mcp(app, cors_config=cors_config or {"allow_origins": ["*"]})
    return app


@pytest.fixture
def mcp_client() -> Iterator[TestClient]:
    app = _make_mcp_app()
    with TestClient(app) as client:
        yield client


def _parse_mcp_response(resp: Any) -> dict[str, Any]:
    content_type = resp.headers.get("content-type", "")
    if "text/event-stream" in content_type or resp.text.lstrip().startswith("event:") or "data: " in resp.text:
        for line in resp.text.strip().split("\n"):
            if line.startswith("data: "):
                return json.loads(line[6:])
        raise AssertionError(f"No SSE data line found: {resp.text!r}")
    return resp.json()


def _assistant(*, assistant_id: str, name: str, team: str = "blue") -> Assistant:
    now = datetime.now(UTC)
    return Assistant(
        assistant_id=assistant_id,
        name=name,
        description=None,
        graph_id="agent",
        user_id="system",
        metadata={"team": team},
        version=1,
        created_at=now,
        updated_at=now,
    )


def _auth_user() -> User:
    return User(identity="alice", is_authenticated=True, permissions=[])


def _session_maker_mock() -> MagicMock:
    session = MagicMock()
    session.scalar = AsyncMock(return_value=None)
    session_cm = MagicMock()
    session_cm.__aenter__ = AsyncMock(return_value=session)
    session_cm.__aexit__ = AsyncMock(return_value=False)
    return MagicMock(return_value=session_cm)


def _post_mcp(client: TestClient, *, method: str, params: dict[str, Any] | None, req_id: int) -> Any:
    return client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}},
        headers=MCP_HEADERS,
    )


def test_unmounted_mcp_returns_404() -> None:
    app = FastAPI()
    with TestClient(app) as client:
        resp = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert resp.status_code == 404


def test_mcp_get_returns_405(mcp_client: TestClient) -> None:
    with patch(
        "aegra_api.adapters.mcp_adapter._authenticate_scope",
        new_callable=AsyncMock,
        return_value=_auth_user(),
    ):
        resp = mcp_client.get("/mcp")
    assert resp.status_code == 405
    assert resp.headers.get("allow") == "POST"


def test_mcp_bad_origin_returns_403() -> None:
    app = _make_mcp_app(cors_config={"allow_origins": ["https://app.example"]})
    with (
        TestClient(app) as client,
        patch(
            "aegra_api.adapters.mcp_adapter._authenticate_scope",
            new_callable=AsyncMock,
            return_value=_auth_user(),
        ),
    ):
        resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            headers={"Origin": "https://evil.example", **MCP_HEADERS},
        )
    assert resp.status_code == 403


@pytest.mark.parametrize(("origin", "expected"), [("https://evil.example", 403), ("http://localhost:6274", 200)])
def test_mcp_without_cors_config_accepts_only_loopback_origins(
    monkeypatch: pytest.MonkeyPatch, origin: str, expected: int
) -> None:
    monkeypatch.setattr("aegra_api.adapters.mcp_adapter.load_http_config", lambda: None)
    app = FastAPI(lifespan=mcp_lifespan)
    mount_mcp(app)
    with (
        TestClient(app) as client,
        patch(
            "aegra_api.adapters.mcp_adapter._authenticate_scope",
            new_callable=AsyncMock,
            return_value=_auth_user(),
        ),
    ):
        resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": _INIT_PARAMS},
            headers={"Origin": origin, **MCP_HEADERS},
        )
    assert resp.status_code == expected, resp.text


def test_mcp_auth_rejects_unauthenticated(mcp_client: TestClient) -> None:
    with patch(
        "aegra_api.adapters.mcp_adapter._authenticate_scope",
        new_callable=AsyncMock,
        side_effect=HTTPException(status_code=401, detail="Authentication required"),
    ):
        resp = _post_mcp(mcp_client, method="initialize", params=_INIT_PARAMS, req_id=1)
    assert resp.status_code == 401


def test_mcp_initialize_succeeds_when_authenticated(mcp_client: TestClient) -> None:
    with patch(
        "aegra_api.adapters.mcp_adapter._authenticate_scope",
        new_callable=AsyncMock,
        return_value=_auth_user(),
    ):
        resp = _post_mcp(mcp_client, method="initialize", params=_INIT_PARAMS, req_id=1)
    assert resp.status_code == 200, resp.text
    data = _parse_mcp_response(resp)
    assert data.get("jsonrpc") == "2.0"
    assert "result" in data


def test_mcp_post_does_not_redirect() -> None:
    """Route registration must accept POST /mcp without a 307 to /mcp/."""
    app = _make_mcp_app()
    with (
        TestClient(app, follow_redirects=False) as client,
        patch(
            "aegra_api.adapters.mcp_adapter._authenticate_scope",
            new_callable=AsyncMock,
            return_value=_auth_user(),
        ),
    ):
        resp = _post_mcp(client, method="initialize", params=_INIT_PARAMS, req_id=1)
    assert resp.status_code != 307
    assert resp.status_code == 200, resp.text


def test_tools_list_search_handler_hides_tool_via_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """``@auth.on.assistants.search`` must hide tools over the real HTTP MCP path."""
    auth = Auth()

    @auth.on.assistants.search
    async def only_blue(ctx: Any, value: Any) -> dict[str, str]:
        return {"team": "blue"}

    monkeypatch.setattr(auth_handlers, "get_auth_instance", lambda: auth)

    visible = _assistant(assistant_id="vis-1", name="Blue Bot", team="blue")
    hidden = _assistant(assistant_id="hid-1", name="Red Bot", team="red")

    async def search_assistants(
        self: AssistantService,
        request: Any,
        *,
        sort_column: Any | None = None,
        sort_asc: bool = False,
    ) -> list[Assistant]:
        filters = await self._dispatch("search", request.model_dump())
        rows = [visible, hidden]
        if not filters:
            return rows
        return [a for a in rows if all(a.metadata.get(k) == v for k, v in filters.items())]

    monkeypatch.setattr(AssistantService, "search_assistants", search_assistants)

    app = _make_mcp_app()
    with (
        TestClient(app) as client,
        patch(
            "aegra_api.adapters.mcp_adapter._authenticate_scope",
            new_callable=AsyncMock,
            return_value=_auth_user(),
        ),
        patch("aegra_api.adapters.mcp_adapter._get_session_maker", return_value=_session_maker_mock()),
        patch("aegra_api.adapters.mcp_adapter.get_langgraph_service") as mock_lg,
        patch(
            "aegra_api.adapters.mcp_adapter._extract_graph_schemas",
            return_value={"input_schema": {"type": "object", "properties": {}}},
        ),
    ):
        mock_lg.return_value.get_graph_for_validation = AsyncMock(return_value=MagicMock())
        _post_mcp(client, method="initialize", params=_INIT_PARAMS, req_id=1)
        resp = _post_mcp(client, method="tools/list", params={}, req_id=2)

    assert resp.status_code == 200, resp.text
    data = _parse_mcp_response(resp)
    assert "result" in data, data
    names = [t["name"] for t in data["result"].get("tools", [])]
    assert "Blue_Bot" in names
    assert "Red_Bot" not in names


def test_tools_call_create_run_handler_denies_via_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """``@auth.on.threads.create_run`` deny must fail tools/call through the HTTP MCP path."""
    auth = Auth()

    @auth.on.threads.create_run
    async def deny_runs(ctx: Any, value: Any) -> bool:
        return False

    monkeypatch.setattr(auth_handlers, "get_auth_instance", lambda: auth)

    assistant = _assistant(assistant_id="a1", name="agent")

    async def search_assistants(
        self: AssistantService,
        request: Any,
        *,
        sort_column: Any | None = None,
        sort_asc: bool = False,
    ) -> list[Assistant]:
        await self._dispatch("search", request.model_dump())
        return [assistant]

    monkeypatch.setattr(AssistantService, "search_assistants", search_assistants)

    app = _make_mcp_app()
    with (
        TestClient(app) as client,
        patch(
            "aegra_api.adapters.mcp_adapter._authenticate_scope",
            new_callable=AsyncMock,
            return_value=_auth_user(),
        ),
        patch("aegra_api.adapters.mcp_adapter._get_session_maker", return_value=_session_maker_mock()),
        patch("aegra_api.adapters.mcp_adapter.get_langgraph_service", return_value=MagicMock()),
        patch("aegra_api.adapters.mcp_adapter.delete_thread_by_id", new_callable=AsyncMock),
        # wait_for_run uses the session maker bound in api.runs
        patch("aegra_api.api.runs._get_session_maker", return_value=_session_maker_mock()),
    ):
        _post_mcp(client, method="initialize", params=_INIT_PARAMS, req_id=1)
        resp = _post_mcp(
            client,
            method="tools/call",
            params={"name": "agent", "arguments": {}},
            req_id=3,
        )

    assert resp.status_code == 200, resp.text
    data = _parse_mcp_response(resp)
    assert "error" in data, data
    # MCP INVALID_PARAMS
    assert data["error"].get("code") == -32602
    assert "Forbidden" in str(data["error"].get("message", ""))


def test_tools_list_and_call_over_10000_same_named_assistants_return_quickly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assistants = [_assistant(assistant_id=f"aaaaaaaa-{i:06d}", name="x") for i in range(10_000)]

    async def search_assistants(
        self: AssistantService,
        request: Any,
        *,
        sort_column: Any | None = None,
        sort_asc: bool = False,
    ) -> list[Assistant]:
        return assistants[request.offset : request.offset + request.limit]

    monkeypatch.setattr(AssistantService, "search_assistants", search_assistants)

    app = _make_mcp_app()
    with (
        TestClient(app) as client,
        patch(
            "aegra_api.adapters.mcp_adapter._authenticate_scope",
            new_callable=AsyncMock,
            return_value=_auth_user(),
        ),
        patch("aegra_api.adapters.mcp_adapter._get_session_maker", return_value=_session_maker_mock()),
        patch("aegra_api.adapters.mcp_adapter.get_langgraph_service", return_value=MagicMock()),
    ):
        _post_mcp(client, method="initialize", params=_INIT_PARAMS, req_id=1)
        start = time.perf_counter()
        list_resp = _post_mcp(client, method="tools/list", params={"cursor": "10100"}, req_id=2)
        call_resp = _post_mcp(client, method="tools/call", params={"name": "missing", "arguments": {}}, req_id=3)
        elapsed = time.perf_counter() - start

    assert list_resp.status_code == 200, list_resp.text
    assert _parse_mcp_response(list_resp)["result"]["tools"] == []
    assert call_resp.status_code == 200, call_resp.text
    assert _parse_mcp_response(call_resp)["error"]["code"] == -32602
    assert elapsed < 5.0


@pytest.mark.asyncio
@pytest.mark.skipif(version("mcp").startswith("1."), reason="needs the MCP SDK 2.x client")
@pytest.mark.parametrize(("mode", "protocol"), [("auto", "2026-07-28"), ("legacy", "2025-11-25")])
async def test_sdk_v2_client_lists_and_calls_tools(monkeypatch: pytest.MonkeyPatch, mode: str, protocol: str) -> None:
    """The stateless 2026-07-28 protocol and the older handshake both reach the caller's tools."""
    calls: list[tuple[str, str]] = []

    async def call_tool(user: User, tool_name: str, arguments: dict[str, Any] | None) -> CallToolResult:
        calls.append(("call", user.identity))
        return CallToolResult(content=[TextContent(type="text", text=f"{tool_name} {arguments}")])

    async def list_tools(user: User, *, cursor: str | None) -> ListToolsResult:
        calls.append(("list", user.identity))
        return ListToolsResult(tools=[Tool(name="agent", inputSchema={"type": "object"})])

    monkeypatch.setattr("aegra_api.adapters.mcp_adapter._call_tool_for_user", call_tool)
    monkeypatch.setattr("aegra_api.adapters.mcp_adapter._list_tools_for_user", list_tools)
    monkeypatch.setattr("aegra_api.adapters.mcp_adapter._authenticate_scope", AsyncMock(return_value=_auth_user()))

    app = _make_mcp_app()
    async with (
        mcp_lifespan(app),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as http_client,
        Client(streamable_http_client("http://localhost/mcp", http_client=http_client), mode=mode) as client,
    ):
        tools = await client.list_tools()
        result = await client.call_tool("agent", {"x": 1})
        assert client.protocol_version == protocol

    assert [tool.name for tool in tools.tools] == ["agent"]
    assert result.content[0].text == "agent {'x': 1}"
    # One listing, from the client: the SDK must not list again to serve the call.
    assert calls == [("list", "alice"), ("call", "alice")]
