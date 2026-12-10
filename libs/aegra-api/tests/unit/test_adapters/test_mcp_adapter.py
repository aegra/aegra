"""Unit tests for the MCP adapter helpers and handlers."""

import json
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from mcp.shared.exceptions import McpError
from mcp.types import INVALID_PARAMS

from aegra_api.adapters import mcp_adapter
from aegra_api.adapters.mcp_adapter import (
    _map_run_result,
    _origin_allowed,
    clean_tool_name,
    inline_json_schema,
    mount_mcp,
    parse_tools_cursor,
)
from aegra_api.models.assistants import Assistant
from aegra_api.models.auth import User


def _assistant(*, assistant_id: str = "a1", name: str = "Support Bot", graph_id: str = "agent") -> Assistant:
    now = datetime.now(UTC)
    return Assistant(
        assistant_id=assistant_id,
        name=name,
        description="Helpful bot",
        graph_id=graph_id,
        user_id="system",
        version=1,
        created_at=now,
        updated_at=now,
    )


def test_clean_tool_name_keeps_safe_characters() -> None:
    assert clean_tool_name("Support_Bot-v1.0") == "Support_Bot-v1.0"


def test_clean_tool_name_replaces_invalid_and_truncates() -> None:
    assert clean_tool_name("Hello World!") == "Hello_World"
    long_name = "a" * 200
    assert len(clean_tool_name(long_name)) == 128


def test_clean_tool_name_falls_back_when_empty() -> None:
    assert clean_tool_name("!!!") == "assistant"


def test_parse_tools_cursor_defaults_and_parses() -> None:
    assert parse_tools_cursor(None) == 0
    assert parse_tools_cursor("") == 0
    assert parse_tools_cursor("20") == 20


def test_parse_tools_cursor_rejects_non_integer() -> None:
    with pytest.raises(McpError) as exc:
        parse_tools_cursor("abc")
    assert exc.value.error.code == INVALID_PARAMS


def test_inline_json_schema_resolves_defs_and_ensures_object() -> None:
    schema = {
        "type": "object",
        "properties": {"msg": {"$ref": "#/$defs/Msg"}},
        "$defs": {"Msg": {"type": "string"}},
    }
    inlined = inline_json_schema(schema)
    assert inlined["type"] == "object"
    assert inlined["properties"]["msg"] == {"type": "string"}
    assert "$defs" not in inlined


def test_inline_json_schema_returns_generic_for_invalid() -> None:
    assert inline_json_schema(None)["type"] == "object"
    assert inline_json_schema({"type": "string"})["type"] == "object"


def test_origin_allowed_for_missing_cors_star_and_loopback() -> None:
    assert _origin_allowed(None, ["https://app.example"]) is True
    assert _origin_allowed("https://app.example", ["https://app.example"]) is True
    assert _origin_allowed("https://other.example", ["*"]) is True
    assert _origin_allowed("http://localhost:3000", []) is True
    assert _origin_allowed("https://evil.example", ["https://app.example"]) is False


def test_map_run_result_success_failed_and_interrupted() -> None:
    ok = _map_run_result("success", {"messages": []}, None)
    assert ok.isError is False
    assert json.loads(ok.content[0].text) == {"messages": []}

    failed = _map_run_result("error", {}, "boom")
    assert failed.isError is True
    assert "boom" in failed.content[0].text

    interrupted = _map_run_result("interrupted", {"__interrupt__": [{"id": "1"}]}, None)
    assert interrupted.isError is True
    payload = json.loads(interrupted.content[0].text)
    assert payload["message"] == "Tool paused for human input"
    assert payload["interrupts"] == [{"id": "1"}]


@pytest.mark.asyncio
async def test_list_tools_for_user_uses_assistant_search() -> None:
    user = User(identity="alice", is_authenticated=True, permissions=[])
    assistant = _assistant()
    service = MagicMock()
    service.user = user
    service.search_assistants = AsyncMock(return_value=[assistant])
    service.langgraph_service.get_graph_for_validation = AsyncMock(
        return_value=MagicMock(get_input_jsonschema=MagicMock(return_value={"type": "object", "properties": {}}))
    )

    session_cm = MagicMock()
    session_cm.__aenter__ = AsyncMock(return_value=MagicMock())
    session_cm.__aexit__ = AsyncMock(return_value=False)

    with (
        patch("aegra_api.adapters.mcp_adapter._get_session_maker", return_value=MagicMock(return_value=session_cm)),
        patch("aegra_api.adapters.mcp_adapter.get_langgraph_service", return_value=MagicMock()),
        patch("aegra_api.adapters.mcp_adapter.AssistantService", return_value=service),
        patch(
            "aegra_api.adapters.mcp_adapter._extract_graph_schemas",
            return_value={"input_schema": {"type": "object", "properties": {"x": {"type": "string"}}}},
        ),
    ):
        result = await mcp_adapter._list_tools_for_user(user, cursor=None)

    assert len(result.tools) == 1
    assert result.tools[0].name == "Support_Bot"
    assert result.tools[0].title == "Support Bot"
    service.search_assistants.assert_awaited_once()


@pytest.mark.asyncio
async def test_call_tool_for_user_runs_wait_path() -> None:
    user = User(identity="alice", is_authenticated=True, permissions=[])
    assistant = _assistant(name="agent")
    service = MagicMock()
    service.search_assistants = AsyncMock(return_value=[assistant])

    session_cm = MagicMock()
    session_cm.__aenter__ = AsyncMock(return_value=MagicMock())
    session_cm.__aexit__ = AsyncMock(return_value=False)
    run_session = MagicMock()
    run_session.__aenter__ = AsyncMock(return_value=MagicMock())
    run_session.__aexit__ = AsyncMock(return_value=False)

    with (
        patch("aegra_api.adapters.mcp_adapter._get_session_maker", return_value=MagicMock(return_value=run_session)),
        patch("aegra_api.adapters.mcp_adapter.get_langgraph_service", return_value=MagicMock()),
        patch("aegra_api.adapters.mcp_adapter.AssistantService", return_value=service),
        patch("aegra_api.adapters.mcp_adapter._assistant_service_for_user", new_callable=AsyncMock) as mock_svc,
        patch("aegra_api.adapters.mcp_adapter._apply_create_run_auth", new_callable=AsyncMock) as mock_auth,
        patch("aegra_api.adapters.mcp_adapter._prepare_run", new_callable=AsyncMock) as mock_prepare,
        patch("aegra_api.adapters.mcp_adapter.executor") as mock_executor,
        patch("aegra_api.adapters.mcp_adapter._read_run_result", new_callable=AsyncMock) as mock_read,
        patch("aegra_api.adapters.mcp_adapter.delete_thread_by_id", new_callable=AsyncMock),
    ):
        mock_svc.return_value = (session_cm, service)
        mock_prepare.return_value = ("run-1", MagicMock(), MagicMock())
        mock_executor.wait_for_completion = AsyncMock()
        mock_read.return_value = ("success", {"ok": True}, None)

        result = await mcp_adapter._call_tool_for_user(user, "agent", {"messages": []})

    assert result.isError is False
    assert json.loads(result.content[0].text) == {"ok": True}
    mock_auth.assert_awaited_once()
    assert mock_auth.await_args is not None
    assert mock_auth.await_args.kwargs["thread_exists"] is False


@pytest.mark.asyncio
async def test_call_tool_for_user_maps_http_4xx_to_invalid_params() -> None:
    user = User(identity="alice", is_authenticated=True, permissions=[])
    assistant = _assistant(name="agent")
    service = MagicMock()
    service.search_assistants = AsyncMock(return_value=[assistant])
    session_cm = MagicMock()
    session_cm.__aenter__ = AsyncMock(return_value=MagicMock())
    session_cm.__aexit__ = AsyncMock(return_value=False)
    run_session = MagicMock()
    run_session.__aenter__ = AsyncMock(return_value=MagicMock())
    run_session.__aexit__ = AsyncMock(return_value=False)

    with (
        patch("aegra_api.adapters.mcp_adapter._get_session_maker", return_value=MagicMock(return_value=run_session)),
        patch("aegra_api.adapters.mcp_adapter._assistant_service_for_user", new_callable=AsyncMock) as mock_svc,
        patch(
            "aegra_api.adapters.mcp_adapter._apply_create_run_auth",
            new_callable=AsyncMock,
            side_effect=HTTPException(status_code=403, detail="denied"),
        ),
        patch("aegra_api.adapters.mcp_adapter.delete_thread_by_id", new_callable=AsyncMock),
    ):
        mock_svc.return_value = (session_cm, service)
        with pytest.raises(McpError) as exc:
            await mcp_adapter._call_tool_for_user(user, "agent", {})
    assert exc.value.error.code == INVALID_PARAMS
    assert exc.value.error.message == "denied"


@pytest.mark.asyncio
async def test_mcp_asgi_rejects_non_post_and_bad_origin() -> None:
    session_manager = MagicMock()
    session_manager.handle_request = AsyncMock()
    asgi = mcp_adapter._McpASGIApp(session_manager)

    sent: list[Any] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    get_scope: dict[str, Any] = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [],
    }
    await asgi(get_scope, receive, send)
    assert any(m.get("type") == "http.response.start" and m.get("status") == 405 for m in sent)

    sent.clear()
    post_scope: dict[str, Any] = {
        "type": "http",
        "method": "POST",
        "path": "/",
        "headers": [(b"origin", b"https://evil.example")],
    }
    with patch("aegra_api.adapters.mcp_adapter._cors_allowed_origins", return_value=["https://app.example"]):
        await asgi(post_scope, receive, send)
    assert any(m.get("type") == "http.response.start" and m.get("status") == 403 for m in sent)
    session_manager.handle_request.assert_not_called()


def test_mount_mcp_registers_route() -> None:
    app = FastAPI()
    mount_mcp(app)
    paths = [getattr(route, "path", "") for route in app.routes]
    assert any(path.rstrip("/") == "/mcp" or path.startswith("/mcp") for path in paths)
