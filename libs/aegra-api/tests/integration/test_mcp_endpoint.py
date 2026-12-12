"""Integration tests for the MCP endpoint."""

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from langgraph_sdk import Auth
from mcp.shared.exceptions import McpError
from mcp.types import INVALID_PARAMS
from starlette.responses import StreamingResponse

from aegra_api.adapters import mcp_adapter
from aegra_api.adapters.mcp_adapter import _guarded, mcp_lifespan, mount_mcp
from aegra_api.core import auth_handlers
from aegra_api.models.assistants import Assistant
from aegra_api.models.auth import User
from aegra_api.models.runs import RunCreate
from aegra_api.services.authenticated import Authenticated
from aegra_api.services.run_preparation import _authorize_create_run

MCP_HEADERS: dict[str, str] = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    async with mcp_lifespan():
        yield


def _make_mcp_app(*, cors_config: dict[str, Any] | None = None) -> FastAPI:
    app = FastAPI(lifespan=_lifespan)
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


def test_unmounted_mcp_returns_404() -> None:
    app = FastAPI()
    with TestClient(app) as client:
        resp = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert resp.status_code == 404


def test_mcp_get_returns_405(mcp_client: TestClient) -> None:
    with patch(
        "aegra_api.adapters.mcp_adapter._authenticate_scope",
        new_callable=AsyncMock,
        return_value=User(identity="alice", is_authenticated=True, permissions=[]),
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
            return_value=User(identity="alice", is_authenticated=True, permissions=[]),
        ),
    ):
        resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            headers={"Origin": "https://evil.example", **MCP_HEADERS},
        )
    assert resp.status_code == 403


def test_mcp_auth_rejects_unauthenticated(mcp_client: TestClient) -> None:
    with patch(
        "aegra_api.adapters.mcp_adapter._authenticate_scope",
        new_callable=AsyncMock,
        side_effect=HTTPException(status_code=401, detail="Authentication required"),
    ):
        resp = mcp_client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0.0.1"},
                },
            },
            headers=MCP_HEADERS,
        )
    assert resp.status_code == 401


def test_mcp_initialize_succeeds_when_authenticated(mcp_client: TestClient) -> None:
    with patch(
        "aegra_api.adapters.mcp_adapter._authenticate_scope",
        new_callable=AsyncMock,
        return_value=User(identity="alice", is_authenticated=True, permissions=[]),
    ):
        resp = mcp_client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0.0.1"},
                },
            },
            headers=MCP_HEADERS,
        )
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
            return_value=User(identity="alice", is_authenticated=True, permissions=[]),
        ),
    ):
        resp = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0.0.1"},
                },
            },
            headers=MCP_HEADERS,
        )
    assert resp.status_code != 307
    assert resp.status_code == 200, resp.text


@pytest.mark.asyncio
async def test_list_tools_search_handler_hides_assistant(monkeypatch: pytest.MonkeyPatch) -> None:
    """An ``@auth.on.assistants.search`` filter must drop hidden assistants from tools/list."""
    auth = Auth()

    @auth.on.assistants.search
    async def only_blue(ctx: Any, value: Any) -> dict[str, str]:
        return {"team": "blue"}

    monkeypatch.setattr(auth_handlers, "get_auth_instance", lambda: auth)

    user = User(identity="alice", is_authenticated=True, permissions=[])
    visible = _assistant(assistant_id="vis-1", name="Blue Bot", team="blue")
    hidden = _assistant(assistant_id="hid-1", name="Red Bot", team="red")

    service = MagicMock()
    service.user = user

    async def _search(request: Any) -> list[Assistant]:
        filters = await service._dispatch("search", request.model_dump())
        rows = [visible, hidden]
        if not filters:
            return rows
        return [a for a in rows if all(a.metadata.get(k) == v for k, v in filters.items())]

    # Real Authenticated._dispatch so the handler above runs.
    service._dispatch = Authenticated._dispatch.__get__(service, Authenticated)
    service.resource = "assistants"
    service.search_assistants = _search
    service.langgraph_service = MagicMock()
    service.langgraph_service.get_graph_for_validation = AsyncMock(return_value=MagicMock())

    session_cm = MagicMock()
    session_cm.__aenter__ = AsyncMock(return_value=MagicMock())
    session_cm.__aexit__ = AsyncMock(return_value=False)

    with (
        patch("aegra_api.adapters.mcp_adapter._get_session_maker", return_value=MagicMock(return_value=session_cm)),
        patch("aegra_api.adapters.mcp_adapter.get_langgraph_service", return_value=MagicMock()),
        patch("aegra_api.adapters.mcp_adapter.AssistantService", return_value=service),
        patch(
            "aegra_api.adapters.mcp_adapter._extract_graph_schemas",
            return_value={"input_schema": {"type": "object", "properties": {}}},
        ),
    ):
        result = await mcp_adapter._list_tools_for_user(user, cursor=None)

    names = [t.name for t in result.tools]
    assert "Blue_Bot" in names
    assert "Red_Bot" not in names


@pytest.mark.asyncio
async def test_call_tool_handler_deny_maps_to_invalid_params(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deny on the run auth chain must surface as INVALID_PARAMS, not an internal leak."""
    auth = Auth()

    @auth.on.threads.create_run
    async def deny_runs(ctx: Any, value: Any) -> bool:
        return False

    monkeypatch.setattr(auth_handlers, "get_auth_instance", lambda: auth)

    user = User(identity="alice", is_authenticated=True, permissions=[])
    assistant = _assistant(assistant_id="a1", name="agent")
    service = MagicMock()
    service.search_assistants = AsyncMock(return_value=[assistant])

    session_cm = MagicMock()
    session_cm.__aenter__ = AsyncMock(return_value=MagicMock())
    session_cm.__aexit__ = AsyncMock(return_value=False)

    async def _denied_wait(*_args: Any, **_kwargs: Any) -> StreamingResponse:
        await _authorize_create_run(user, "thread-1", RunCreate(assistant_id="a1", input={}))
        raise AssertionError("create_run deny should have raised")

    with (
        patch("aegra_api.adapters.mcp_adapter._get_session_maker", return_value=MagicMock(return_value=session_cm)),
        patch("aegra_api.adapters.mcp_adapter.get_langgraph_service", return_value=MagicMock()),
        patch("aegra_api.adapters.mcp_adapter.AssistantService", return_value=service),
        patch("aegra_api.adapters.mcp_adapter.wait_for_run", new_callable=AsyncMock, side_effect=_denied_wait),
        patch("aegra_api.adapters.mcp_adapter.delete_thread_by_id", new_callable=AsyncMock),
        pytest.raises(McpError) as exc,
    ):
        await _guarded("tools/call", mcp_adapter._call_tool_for_user(user, "agent", {}))

    assert exc.value.error.code == INVALID_PARAMS
    assert "Forbidden" in exc.value.error.message
