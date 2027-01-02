"""Unit tests for the MCP adapter helpers and handlers."""

import json
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, INVALID_PARAMS, ErrorData
from starlette.responses import StreamingResponse

from aegra_api.adapters import mcp_adapter
from aegra_api.adapters.mcp_adapter import (
    _guarded,
    _map_wait_body,
    _origin_allowed,
    clean_tool_name,
    cors_origin_settings,
    inline_json_schema,
    mount_mcp,
    parse_tools_cursor,
    short_assistant_suffix,
    tool_name_for_assistant,
)
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.models.assistants import Assistant
from aegra_api.models.auth import User
from aegra_api.services import thread_hooks
from aegra_api.services.run_waiters import ERROR_KEY
from aegra_api.services.thread_hooks import ThreadDeletedEvent, ThreadHookDispatcher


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


def test_parse_tools_cursor_rejects_unicode_digit() -> None:
    with pytest.raises(McpError) as exc:
        parse_tools_cursor("²")
    assert exc.value.error.code == INVALID_PARAMS


def test_tool_name_collision_adds_assistant_id_suffix() -> None:
    first = _assistant(assistant_id="11111111-aaaa-bbbb-cccc-ddddeeee0001", name="Assistant for agent")
    second = _assistant(assistant_id="22222222-aaaa-bbbb-cccc-ddddeeee0002", name="Assistant for agent")
    taken: set[str] = set()
    name1 = tool_name_for_assistant(first, taken)
    taken.add(name1)
    name2 = tool_name_for_assistant(second, taken)
    assert name1 == "Assistant_for_agent"
    assert name2 == f"Assistant_for_agent_{short_assistant_suffix(second.assistant_id)}"
    assert name1 != name2


def test_tool_name_collision_with_max_length_names_terminates() -> None:
    """Truncating a 128-char base must leave room for suffix/counter (no hang)."""
    long_name = "A" * 200
    first = _assistant(assistant_id="11111111-aaaa-bbbb-cccc-ddddeeee0001", name=long_name)
    second = _assistant(assistant_id="22222222-aaaa-bbbb-cccc-ddddeeee0002", name=long_name)
    third = _assistant(assistant_id="33333333-aaaa-bbbb-cccc-ddddeeee0003", name=long_name)
    taken: set[str] = set()
    name1 = tool_name_for_assistant(first, taken)
    taken.add(name1)
    name2 = tool_name_for_assistant(second, taken)
    taken.add(name2)
    name3 = tool_name_for_assistant(third, taken)
    assert len(name1) <= 128
    assert len(name2) <= 128
    assert len(name3) <= 128
    assert len({name1, name2, name3}) == 3


def _name_all(assistants: list[Assistant], *, share_counters: bool) -> list[str]:
    taken: set[str] = set()
    counters: dict[tuple[str, int], int] = {}
    names: list[str] = []
    for assistant in assistants:
        name = tool_name_for_assistant(assistant, taken, counters=counters if share_counters else None)
        taken.add(name)
        names.append(name)
    return names


def test_naming_10000_assistants_sharing_name_and_id_prefix_is_fast_and_unique() -> None:
    assistants = [_assistant(assistant_id=f"aaaaaaaa-{i:06d}", name="x") for i in range(10_000)]

    start = time.perf_counter()
    names = _name_all(assistants, share_counters=True)
    elapsed = time.perf_counter() - start

    assert elapsed < 1.0
    assert len(set(names)) == 10_000
    assert names[:3] == ["x", "x_aaaaaaaa", "x_aaaaaaaa_2"]
    assert names[-1] == "x_aaaaaaaa_9999"


def test_naming_long_names_that_truncate_to_one_stem_is_fast_and_unique() -> None:
    # Distinct 128-char bases whose suffixed forms truncate to the same stem share one numbered namespace.
    assistants = [
        _assistant(assistant_id=f"aaaaaaaa-{i:06d}-{copy}", name="A" * 119 + f"{i:09d}")
        for i in range(5_000)
        for copy in range(2)
    ]

    start = time.perf_counter()
    names = _name_all(assistants, share_counters=True)
    elapsed = time.perf_counter() - start

    assert elapsed < 1.0
    assert len(set(names)) == len(assistants)
    assert all(len(name) <= 128 for name in names)


def test_shared_counters_give_the_same_names_as_probing_from_two() -> None:
    assistants = (
        [_assistant(assistant_id=f"aaaaaaaa-{i:04d}", name="x") for i in range(120)]
        + [
            _assistant(assistant_id="pre-1", name="x_bbbbbbbb_3"),
            _assistant(assistant_id="pre-2", name="x_bbbbbbbb_11"),
        ]
        + [_assistant(assistant_id=f"bbbbbbbb-{i:04d}", name="x") for i in range(30)]
        + [
            _assistant(assistant_id=f"aaaaaaaa-{i:04d}-{c}", name="B" * 119 + f"{i:09d}")
            for i in range(40)
            for c in "xy"
        ]
        + [_assistant(assistant_id=f"aaaaaaaa-late-{i}", name="x") for i in range(5)]
    )

    assert _name_all(assistants, share_counters=True) == _name_all(assistants, share_counters=False)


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


def test_cors_origin_settings_regex_only_does_not_fallback_to_star() -> None:
    origins, regex = cors_origin_settings({"allow_origin_regex": r"https://.*\\.example"})
    assert origins == []
    assert regex == r"https://.*\\.example"


def test_cors_origin_settings_allows_no_extra_origin_without_cors() -> None:
    origins, regex = cors_origin_settings(None)
    assert origins == []
    assert regex is None


def test_cors_origin_settings_ignores_the_implicit_wildcard_of_a_cors_block() -> None:
    origins, regex = cors_origin_settings({"allow_credentials": True})
    assert origins == []
    assert regex is None


def test_cors_origin_settings_keeps_an_explicit_wildcard() -> None:
    origins, _regex = cors_origin_settings({"allow_origins": ["*"]})
    assert origins == ["*"]


def test_default_config_rejects_a_remote_origin_and_allows_loopback() -> None:
    origins, regex = cors_origin_settings(None)
    assert _origin_allowed("https://evil.example", origins, regex) is False
    assert _origin_allowed("http://localhost:6274", origins, regex) is True
    assert _origin_allowed(None, origins, regex) is True


def test_origin_allowed_for_missing_cors_star_and_loopback() -> None:
    assert _origin_allowed(None, ["https://app.example"], None) is True
    assert _origin_allowed("https://app.example", ["https://app.example"], None) is True
    assert _origin_allowed("https://other.example", ["*"], None) is True
    assert _origin_allowed("http://localhost:3000", [], None) is True
    assert _origin_allowed("https://evil.example", ["https://app.example"], None) is False
    assert _origin_allowed("https://app.example", [], r"https://app\.example") is True
    assert _origin_allowed("https://evil.example", [], r"https://app\.example") is False


def test_map_wait_body_success_error_timeout_and_interrupted() -> None:
    ok = _map_wait_body({"messages": []})
    assert ok.isError is False
    assert json.loads(ok.content[0].text) == {"messages": []}

    failed = _map_wait_body({ERROR_KEY: {"error": "Error", "message": "boom"}})
    assert failed.isError is True
    payload = json.loads(failed.content[0].text)
    assert payload == {"error": "Error", "message": "boom"}

    timed_out = _map_wait_body({ERROR_KEY: {"error": "TimeoutError", "message": "timed out"}})
    assert timed_out.isError is True
    assert json.loads(timed_out.content[0].text)["error"] == "TimeoutError"

    interrupted = _map_wait_body({"__interrupt__": [{"id": "1"}]})
    assert interrupted.isError is True
    interrupt_payload = json.loads(interrupted.content[0].text)
    assert interrupt_payload["message"] == "Tool paused for human input"
    assert interrupt_payload["interrupts"] == [{"id": "1"}]

    # A plain ``interrupts`` key is graph output, not a pause signal.
    plain = _map_wait_body({"interrupts": [{"id": "1"}]})
    assert plain.isError is False


@pytest.mark.asyncio
async def test_guarded_maps_http_4xx_keeps_mcp_and_hides_internals() -> None:
    with pytest.raises(McpError) as invalid:
        await _guarded("op", _raise_http(400, "bad field"))
    assert invalid.value.error.code == INVALID_PARAMS
    assert invalid.value.error.message == "bad field"

    with pytest.raises(McpError) as mcp_err:
        await _guarded("op", _raise_mcp())
    assert mcp_err.value.error.code == INVALID_PARAMS
    assert mcp_err.value.error.message == "already mcp"

    with pytest.raises(McpError) as internal:
        await _guarded("op", _raise_runtime("SELECT * FROM secrets"))
    assert internal.value.error.code == INTERNAL_ERROR
    assert "SELECT" not in internal.value.error.message
    assert internal.value.error.message == "Internal error"


async def _raise_http(status: int, detail: str) -> None:
    raise HTTPException(status_code=status, detail=detail)


async def _raise_mcp() -> None:
    raise McpError(ErrorData(code=INVALID_PARAMS, message="already mcp"))


async def _raise_runtime(message: str) -> None:
    raise RuntimeError(message)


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
    service.search_assistants.assert_awaited()


def _paged_service(assistants: list[Assistant]) -> MagicMock:
    async def _search(request: Any, **_kwargs: Any) -> list[Assistant]:
        return assistants[request.offset : request.offset + request.limit]

    service = MagicMock()
    service.search_assistants = AsyncMock(side_effect=_search)
    return service


def _session_maker() -> MagicMock:
    session_cm = MagicMock()
    session_cm.__aenter__ = AsyncMock(return_value=MagicMock())
    session_cm.__aexit__ = AsyncMock(return_value=False)
    return MagicMock(return_value=session_cm)


@pytest.mark.asyncio
async def test_list_tools_with_cursor_past_10000_same_named_assistants_is_fast() -> None:
    user = User(identity="alice", is_authenticated=True, permissions=[])
    assistants = [_assistant(assistant_id=f"aaaaaaaa-{i:06d}", name="x") for i in range(10_000)]
    service = _paged_service(assistants)

    with (
        patch("aegra_api.adapters.mcp_adapter._get_session_maker", return_value=_session_maker()),
        patch("aegra_api.adapters.mcp_adapter.get_langgraph_service", return_value=MagicMock()),
        patch("aegra_api.adapters.mcp_adapter.AssistantService", return_value=service),
    ):
        start = time.perf_counter()
        result = await mcp_adapter._list_tools_for_user(user, cursor="10100")
        elapsed = time.perf_counter() - start

    assert result.tools == []
    assert result.nextCursor is None
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_resolve_tool_over_10000_same_named_assistants_is_fast() -> None:
    assistants = [_assistant(assistant_id=f"aaaaaaaa-{i:06d}", name="x") for i in range(10_000)]
    service = _paged_service(assistants)

    start = time.perf_counter()
    last = await mcp_adapter._resolve_assistant_for_tool(service, "x_aaaaaaaa_9999")
    with pytest.raises(McpError) as exc:
        await mcp_adapter._resolve_assistant_for_tool(service, "missing")
    elapsed = time.perf_counter() - start

    assert last.assistant_id == "aaaaaaaa-009999"
    assert exc.value.error.code == INVALID_PARAMS
    assert elapsed < 2.0


@pytest.mark.asyncio
async def test_call_tool_for_user_closes_session_before_wait() -> None:
    user = User(identity="alice", is_authenticated=True, permissions=[])
    assistant = _assistant(name="agent")
    service = MagicMock()
    service.search_assistants = AsyncMock(return_value=[assistant])

    session_exit = AsyncMock(return_value=False)
    session_cm = MagicMock()
    session_cm.__aenter__ = AsyncMock(return_value=MagicMock())
    session_cm.__aexit__ = session_exit

    order: list[str] = []

    async def _track_exit(*_args: Any, **_kwargs: Any) -> bool:
        order.append("session_exit")
        return False

    session_exit.side_effect = _track_exit

    async def _fake_wait(*_args: Any, **_kwargs: Any) -> StreamingResponse:
        order.append("wait_for_run")

        async def _body() -> Any:
            yield json.dumps({"ok": True}).encode()

        return StreamingResponse(_body(), media_type="application/json")

    with (
        patch("aegra_api.adapters.mcp_adapter._get_session_maker", return_value=MagicMock(return_value=session_cm)),
        patch("aegra_api.adapters.mcp_adapter.get_langgraph_service", return_value=MagicMock()),
        patch("aegra_api.adapters.mcp_adapter.AssistantService", return_value=service),
        patch("aegra_api.adapters.mcp_adapter.wait_for_run", new_callable=AsyncMock, side_effect=_fake_wait),
        patch("aegra_api.adapters.mcp_adapter.delete_thread_by_id", new_callable=AsyncMock),
    ):
        result = await mcp_adapter._call_tool_for_user(user, "agent", {"messages": []})

    assert result.isError is False
    assert json.loads(result.content[0].text) == {"ok": True}
    assert order == ["session_exit", "wait_for_run"]


@pytest.mark.asyncio
async def test_call_tool_for_user_cleanup_reaches_the_thread_deleted_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """tools/call deletes its thread through delete_thread_by_id, so a configured thread_deleted hook gets the thread."""
    user = User(identity="alice", is_authenticated=True, permissions=[])
    service = MagicMock()
    service.search_assistants = AsyncMock(return_value=[_assistant(name="agent")])
    lookup_session = MagicMock()
    lookup_session.__aenter__ = AsyncMock(return_value=MagicMock())
    lookup_session.__aexit__ = AsyncMock(return_value=False)
    run_threads: list[str] = []

    async def _fake_wait(thread_id: str, *_args: Any, **_kwargs: Any) -> StreamingResponse:
        run_threads.append(thread_id)

        async def _body() -> AsyncIterator[bytes]:
            yield json.dumps({"ok": True}).encode()

        return StreamingResponse(_body(), media_type="application/json")

    def _stored_thread(_stmt: object) -> ThreadORM:
        return ThreadORM(thread_id=run_threads[0], user_id="alice", status="idle", metadata_json={"box": "1"})

    def _deleted_row(_stmt: object) -> MagicMock:
        # Result.first() is synchronous.
        return MagicMock(first=MagicMock(return_value=(run_threads[0], "alice", {"box": "1"})))

    cleanup_session = AsyncMock()
    cleanup_session.scalars.return_value = MagicMock(all=MagicMock(return_value=[]))
    cleanup_session.scalar.side_effect = _stored_thread
    cleanup_session.execute.side_effect = _deleted_row
    cleanup_maker = MagicMock()
    cleanup_maker.return_value.__aenter__ = AsyncMock(return_value=cleanup_session)
    cleanup_maker.return_value.__aexit__ = AsyncMock(return_value=False)
    db = MagicMock()
    db.get_checkpointer.return_value = AsyncMock()

    events: list[ThreadDeletedEvent] = []

    async def _hook(event: ThreadDeletedEvent) -> None:
        events.append(event)

    dispatcher = ThreadHookDispatcher()
    dispatcher.configure(_hook)
    monkeypatch.setattr(thread_hooks, "thread_hook_dispatcher", dispatcher)

    with (
        patch("aegra_api.adapters.mcp_adapter._get_session_maker", return_value=MagicMock(return_value=lookup_session)),
        patch("aegra_api.adapters.mcp_adapter.get_langgraph_service", return_value=MagicMock()),
        patch("aegra_api.adapters.mcp_adapter.AssistantService", return_value=service),
        patch("aegra_api.adapters.mcp_adapter.wait_for_run", new_callable=AsyncMock, side_effect=_fake_wait),
        patch("aegra_api.services.run_cleanup._get_session_maker", return_value=cleanup_maker),
        patch("aegra_api.services.run_cleanup.db_manager", db),
    ):
        result = await mcp_adapter._call_tool_for_user(user, "agent", {"messages": []})
    await dispatcher.stop()

    assert result.isError is False
    cleanup_session.commit.assert_awaited_once()
    assert events == [{"thread_id": run_threads[0], "user_id": "alice", "metadata": {"box": "1"}}]


@pytest.mark.asyncio
async def test_call_tool_for_user_maps_http_4xx_via_guarded_path() -> None:
    user = User(identity="alice", is_authenticated=True, permissions=[])
    assistant = _assistant(name="agent")
    service = MagicMock()
    service.search_assistants = AsyncMock(return_value=[assistant])
    session_cm = MagicMock()
    session_cm.__aenter__ = AsyncMock(return_value=MagicMock())
    session_cm.__aexit__ = AsyncMock(return_value=False)

    with (
        patch("aegra_api.adapters.mcp_adapter._get_session_maker", return_value=MagicMock(return_value=session_cm)),
        patch("aegra_api.adapters.mcp_adapter.get_langgraph_service", return_value=MagicMock()),
        patch("aegra_api.adapters.mcp_adapter.AssistantService", return_value=service),
        patch(
            "aegra_api.adapters.mcp_adapter.wait_for_run",
            new_callable=AsyncMock,
            side_effect=HTTPException(status_code=403, detail="denied"),
        ),
        patch("aegra_api.adapters.mcp_adapter.delete_thread_by_id", new_callable=AsyncMock),
        pytest.raises(McpError) as exc,
    ):
        await _guarded("tools/call", mcp_adapter._call_tool_for_user(user, "agent", {}))
    assert exc.value.error.code == INVALID_PARAMS
    assert exc.value.error.message == "denied"


@pytest.mark.asyncio
async def test_mcp_asgi_rejects_non_post_and_bad_origin() -> None:
    session_manager = MagicMock()
    session_manager.handle_request = AsyncMock()
    asgi = mcp_adapter._McpASGIApp(
        session_manager,
        allowed_origins=["https://app.example"],
        allow_origin_regex=None,
    )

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
    await asgi(post_scope, receive, send)
    assert any(m.get("type") == "http.response.start" and m.get("status") == 403 for m in sent)
    session_manager.handle_request.assert_not_called()


def test_mount_mcp_registers_route_not_mount() -> None:
    app = FastAPI()
    mount_mcp(app, cors_config={"allow_origins": ["https://app.example"]})
    paths = [getattr(route, "path", None) for route in app.router.routes]
    assert "/mcp" in paths
    mounts = [route for route in app.router.routes if route.__class__.__name__ == "Mount"]
    assert not any(getattr(m, "path", None) == "/mcp" for m in mounts)
