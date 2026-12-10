"""MCP adapter — exposes assistants as MCP tools at ``POST /mcp``.

Uses the official ``mcp`` SDK (streamable HTTP, stateless JSON). Tools are
assistants the caller can see; list/call go through assistant search and the
same run path as ``POST /runs/wait``.
"""

from __future__ import annotations

import contextvars
import copy
import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import mcp.types as mcp_types
import structlog
from fastapi import FastAPI, HTTPException
from mcp.server.lowlevel.server import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, INVALID_PARAMS, ErrorData
from sqlalchemy import select
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import Receive, Scope, Send

from aegra_api.config import load_http_config
from aegra_api.core.auth_deps import _to_user_model
from aegra_api.core.auth_middleware import get_auth_backend
from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import _get_session_maker
from aegra_api.models.assistants import Assistant, AssistantSearchRequest
from aegra_api.models.auth import User
from aegra_api.models.runs import RunCreate
from aegra_api.services.assistant_service import AssistantService, _extract_graph_schemas
from aegra_api.services.executor import executor
from aegra_api.services.langgraph_service import get_langgraph_service
from aegra_api.services.run_cleanup import _CLEANUP_ERRORS, delete_thread_by_id
from aegra_api.services.run_preparation import _apply_create_run_auth, _prepare_run
from aegra_api.settings import settings

logger = structlog.get_logger(__name__)

_current_user: contextvars.ContextVar[User | None] = contextvars.ContextVar("_mcp_current_user", default=None)

_TOOL_NAME_INVALID = re.compile(r"[^a-zA-Z0-9_.\-]+")
_TOOL_PAGE_SIZE = 50
_GENERIC_INPUT_SCHEMA: dict[str, Any] = {"type": "object", "additionalProperties": True}

_session_manager: StreamableHTTPSessionManager | None = None
_mcp_server: Server | None = None


def clean_tool_name(name: str) -> str:
    """Normalize an assistant name to an MCP tool name (letters, digits, `_-.`, max 128)."""
    cleaned = _TOOL_NAME_INVALID.sub("_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    if not cleaned:
        cleaned = "assistant"
    return cleaned[:128]


def parse_tools_cursor(cursor: str | None) -> int:
    """Parse ``tools/list`` cursor as a non-negative offset string."""
    if cursor is None or cursor == "":
        return 0
    if not cursor.isdigit():
        raise McpError(ErrorData(code=INVALID_PARAMS, message="cursor must be a non-negative integer string"))
    return int(cursor)


def inline_json_schema(schema: Mapping[str, Any] | None) -> dict[str, Any]:
    """Inline ``$ref`` pointers under ``$defs`` / ``definitions`` for MCP clients."""
    if not isinstance(schema, Mapping):
        return dict(_GENERIC_INPUT_SCHEMA)

    root = copy.deepcopy(dict(schema))
    defs: dict[str, Any] = {}
    if isinstance(root.get("$defs"), dict):
        defs.update(root["$defs"])
    if isinstance(root.get("definitions"), dict):
        defs.update(root["definitions"])

    def _resolve(node: Any, stack: frozenset[str]) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/"):
                key = ref.rsplit("/", 1)[-1]
                if key in stack:
                    return {"type": "object"}
                target = defs.get(key)
                if isinstance(target, dict):
                    return _resolve(copy.deepcopy(target), stack | {key})
                return {"type": "object"}
            return {k: _resolve(v, stack) for k, v in node.items() if k not in ("$defs", "definitions")}
        if isinstance(node, list):
            return [_resolve(item, stack) for item in node]
        return node

    resolved = _resolve(root, frozenset())
    if not isinstance(resolved, dict):
        return dict(_GENERIC_INPUT_SCHEMA)
    if resolved.get("type") != "object":
        if "properties" in resolved or "additionalProperties" in resolved:
            resolved["type"] = "object"
        else:
            return dict(_GENERIC_INPUT_SCHEMA)
    return resolved


def _http_detail_message(detail: object) -> str:
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):
        return json.dumps(detail)
    if isinstance(detail, dict):
        return json.dumps(detail)
    return "Request not allowed"


def _invalid_params(message: str) -> McpError:
    return McpError(ErrorData(code=INVALID_PARAMS, message=message))


def _internal_error() -> McpError:
    return McpError(ErrorData(code=INTERNAL_ERROR, message="Internal error"))


def _origin_allowed(origin: str | None, allowed_origins: Sequence[str]) -> bool:
    """Allow missing Origin, configured CORS origins, ``*``, and loopback hosts."""
    if origin is None or origin == "":
        return True
    if "*" in allowed_origins or origin in allowed_origins:
        return True
    try:
        host = (urlparse(origin).hostname or "").lower()
    except ValueError:
        return False
    return host in {"localhost", "127.0.0.1", "::1"}


def _cors_allowed_origins() -> list[str]:
    http_cfg = load_http_config() or {}
    cors = http_cfg.get("cors") or {}
    origins = cors.get("allow_origins")
    if isinstance(origins, list):
        return [str(o) for o in origins]
    return ["*"]


async def _assistant_service_for_user(user: User) -> tuple[Any, AssistantService]:
    """Open a DB session and build ``AssistantService`` for ``user``."""
    maker = _get_session_maker()
    session_cm = maker()
    session = await session_cm.__aenter__()
    service = AssistantService(session, user, get_langgraph_service())
    return session_cm, service


async def _input_schema_for_assistant(service: AssistantService, assistant: Assistant) -> dict[str, Any] | None:
    try:
        graph = await service.langgraph_service.get_graph_for_validation(assistant.graph_id, user=service.user)
        schemas = _extract_graph_schemas(graph)
        raw = schemas.get("input_schema")
        if raw is None:
            return dict(_GENERIC_INPUT_SCHEMA)
        return inline_json_schema(raw if isinstance(raw, dict) else None)
    except Exception:
        logger.warning(
            "mcp_input_schema_failed",
            assistant_id=assistant.assistant_id,
            graph_id=assistant.graph_id,
            exc_info=True,
        )
        return None


async def _tools_from_assistants(assistants: Sequence[Assistant], service: AssistantService) -> list[mcp_types.Tool]:
    tools: list[mcp_types.Tool] = []
    seen: set[str] = set()
    for assistant in assistants:
        name = clean_tool_name(assistant.name)
        if name in seen:
            logger.warning(
                "mcp_duplicate_tool_name",
                tool_name=name,
                skipped_assistant_id=assistant.assistant_id,
            )
            continue
        schema = await _input_schema_for_assistant(service, assistant)
        if schema is None:
            logger.warning(
                "mcp_skip_assistant_without_schema",
                assistant_id=assistant.assistant_id,
                name=assistant.name,
            )
            continue
        seen.add(name)
        description = assistant.description or f"Run assistant '{assistant.name}'"
        tools.append(
            mcp_types.Tool(
                name=name,
                title=assistant.name,
                description=description,
                inputSchema=schema,
            )
        )
    return tools


async def _list_tools_for_user(user: User, *, cursor: str | None) -> mcp_types.ListToolsResult:
    offset = parse_tools_cursor(cursor)
    session_cm, service = await _assistant_service_for_user(user)
    try:
        request = AssistantSearchRequest(limit=_TOOL_PAGE_SIZE, offset=offset)
        assistants = await service.search_assistants(request)
        tools = await _tools_from_assistants(assistants, service)
        next_cursor = str(offset + _TOOL_PAGE_SIZE) if len(assistants) >= _TOOL_PAGE_SIZE else None
        return mcp_types.ListToolsResult(tools=tools, nextCursor=next_cursor)
    finally:
        await session_cm.__aexit__(None, None, None)


async def _find_assistants_for_tool_name(service: AssistantService, tool_name: str) -> list[Assistant]:
    matches: list[Assistant] = []
    offset = 0
    while True:
        batch = await service.search_assistants(AssistantSearchRequest(limit=100, offset=offset))
        for assistant in batch:
            if clean_tool_name(assistant.name) == tool_name:
                matches.append(assistant)
        if len(batch) < 100:
            break
        offset += 100
    return matches


async def _read_run_result(run_id: str, thread_id: str, user_id: str) -> tuple[str, dict[str, Any], str | None]:
    maker = _get_session_maker()
    async with maker() as session:
        run_orm = await session.scalar(
            select(RunORM).where(
                RunORM.run_id == run_id,
                RunORM.thread_id == thread_id,
                RunORM.user_id == user_id,
            )
        )
    if not run_orm:
        return "error", {}, "Run not found"
    return run_orm.status, run_orm.output or {}, run_orm.error_message


def _map_run_result(status: str, output: dict[str, Any], error_msg: str | None) -> mcp_types.CallToolResult:
    if status == "success":
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text=json.dumps(output))],
            isError=False,
        )
    if status == "interrupted":
        interrupts = output.get("__interrupt__", output.get("interrupts", output))
        text = json.dumps(
            {
                "message": "Tool paused for human input",
                "interrupts": interrupts,
            }
        )
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text=text)],
            isError=True,
        )
    message = error_msg or f"Graph execution ended with status '{status}'"
    return mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text=json.dumps({"error": message}))],
        isError=True,
    )


async def _call_tool_for_user(user: User, tool_name: str, arguments: dict[str, Any] | None) -> mcp_types.CallToolResult:
    session_cm, service = await _assistant_service_for_user(user)
    try:
        try:
            matches = await _find_assistants_for_tool_name(service, tool_name)
        except HTTPException as exc:
            if 400 <= exc.status_code < 500:
                raise _invalid_params(_http_detail_message(exc.detail)) from exc
            logger.exception("mcp_assistant_search_failed", tool_name=tool_name)
            raise _internal_error() from exc

        if not matches:
            raise _invalid_params(f"Unknown tool '{tool_name}'")
        if len(matches) > 1:
            raise _invalid_params(f"Duplicate tool name '{tool_name}'")

        assistant = matches[0]
        request = RunCreate(assistant_id=assistant.assistant_id, input=arguments or {})
        thread_id = str(uuid4())
        run_id: str | None = None

        maker = _get_session_maker()
        try:
            try:
                async with maker() as session:
                    await _apply_create_run_auth(user, thread_id, request, session=session, thread_exists=False)
                    run_id, _run, _job = await _prepare_run(session, thread_id, request, user, initial_status="pending")
            except HTTPException as exc:
                if 400 <= exc.status_code < 500:
                    raise _invalid_params(_http_detail_message(exc.detail)) from exc
                logger.exception("mcp_run_preparation_http_error", tool_name=tool_name)
                raise _internal_error() from exc
            except McpError:
                raise
            except Exception as exc:
                logger.exception("mcp_run_preparation_failed", tool_name=tool_name)
                raise _internal_error() from exc

            assert run_id is not None
            try:
                await executor.wait_for_completion(run_id, timeout=settings.worker.BG_JOB_TIMEOUT_SECS)
            except TimeoutError as exc:
                raise _invalid_params("Graph execution timed out") from exc

            status, output, error_msg = await _read_run_result(run_id, thread_id, user.identity)
            return _map_run_result(status, output, error_msg)
        finally:
            try:
                await delete_thread_by_id(thread_id, user.identity)
            except _CLEANUP_ERRORS:
                logger.exception("mcp_thread_cleanup_failed", thread_id=thread_id)
    finally:
        await session_cm.__aexit__(None, None, None)


def _build_mcp_server() -> Server:
    server: Server = Server("aegra")

    @server.list_tools()
    async def _list_tools(req: mcp_types.ListToolsRequest) -> mcp_types.ListToolsResult:
        user = _current_user.get()
        if user is None:
            raise _invalid_params("Authentication required")
        cursor = req.params.cursor if req.params is not None else None
        return await _list_tools_for_user(user, cursor=cursor)

    # Register manually so McpError becomes JSON-RPC invalid/internal errors.
    # ``@server.call_tool`` swallows Exception into CallToolResult.isError.
    async def _call_tool_handler(req: mcp_types.CallToolRequest) -> mcp_types.ServerResult:
        user = _current_user.get()
        if user is None:
            raise _invalid_params("Authentication required")
        result = await _call_tool_for_user(user, req.params.name, req.params.arguments)
        return mcp_types.ServerResult(result)

    server.request_handlers[mcp_types.CallToolRequest] = _call_tool_handler
    return server


async def _authenticate_scope(scope: Scope, receive: Receive) -> User:
    request = Request(scope, receive)
    backend = get_auth_backend()
    try:
        result = await backend.authenticate(request)
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Authentication failed") from exc
    if result is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    _credentials, user_obj = result
    return _to_user_model(user_obj)


class _McpASGIApp:
    """ASGI entry for ``/mcp``: auth, Origin check, POST-only, then session manager."""

    def __init__(self, session_manager: StreamableHTTPSessionManager) -> None:
        self._session_manager = session_manager

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            # Mounted apps should not handle lifespan; parent owns it.
            return

        if scope["type"] != "http":
            response: Response = JSONResponse(status_code=400, content={"error": "Unsupported scope type"})
            await response(scope, receive, send)
            return

        method = scope.get("method", "GET").upper()
        if method != "POST":
            response = Response(status_code=405, headers={"Allow": "POST"})
            await response(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        origin = headers.get("origin")
        if not _origin_allowed(origin, _cors_allowed_origins()):
            response = JSONResponse(status_code=403, content={"error": "Origin not allowed"})
            await response(scope, receive, send)
            return

        try:
            user = await _authenticate_scope(scope, receive)
        except HTTPException as exc:
            response = JSONResponse(
                status_code=exc.status_code,
                content={"error": _http_detail_message(exc.detail)},
            )
            await response(scope, receive, send)
            return

        token = _current_user.set(user)
        try:
            await self._session_manager.handle_request(scope, receive, send)
        finally:
            _current_user.reset(token)


def mount_mcp(app: FastAPI) -> None:
    """Mount the MCP streamable HTTP endpoint at ``/mcp``."""
    global _session_manager, _mcp_server

    _mcp_server = _build_mcp_server()
    _session_manager = StreamableHTTPSessionManager(
        app=_mcp_server,
        json_response=True,
        stateless=True,
        # Match mcp SDK default; Aegra has no separate app-wide body cap.
        max_request_body_size=4_194_304,
    )
    app.mount("/mcp", _McpASGIApp(_session_manager))
    logger.info("mcp_mounted", transport="streamable-http", tools="assistants")


@asynccontextmanager
async def mcp_lifespan() -> AsyncIterator[None]:
    """Run the MCP session manager task group for the app lifespan."""
    if _session_manager is None:
        yield
        return
    async with _session_manager.run():
        yield
