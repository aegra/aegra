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
from collections.abc import Awaitable, Mapping, Sequence
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import mcp.types as mcp_types
import structlog
from fastapi import FastAPI, HTTPException
from mcp.server.lowlevel.server import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.types import INTERNAL_ERROR, INVALID_PARAMS
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import Receive, Scope, Send

from aegra_api.api.runs import wait_for_run
from aegra_api.config import CorsConfig, load_http_config
from aegra_api.core.auth_deps import _to_user_model
from aegra_api.core.auth_middleware import get_auth_backend
from aegra_api.core.orm import Assistant as AssistantORM
from aegra_api.core.orm import _get_session_maker
from aegra_api.core.route_merger import McpRoute
from aegra_api.models.assistants import Assistant, AssistantSearchRequest
from aegra_api.models.auth import User
from aegra_api.models.runs import RunCreate
from aegra_api.services.assistant_service import AssistantService, _extract_graph_schemas
from aegra_api.services.langgraph_service import get_langgraph_service
from aegra_api.services.run_cleanup import _CLEANUP_ERRORS, delete_thread_by_id
from aegra_api.services.run_waiters import ERROR_KEY

# SDK 2.x renamed these APIs, and the 1.x lock hides the new names from the type checker.
# Result types need no branch: both majors accept and emit the camelCase wire names.
try:
    from mcp.shared.exceptions import MCPError  # ty: ignore[unresolved-import]
except ImportError:
    from mcp.shared.exceptions import McpError as MCPError

    _SDK_V2 = False
else:
    _SDK_V2 = True

logger = structlog.get_logger(__name__)

# JSON Schema keywords whose value is a schema or a list of schemas.
_SCHEMA_KEYWORDS = frozenset(
    {
        "additionalItems",
        "additionalProperties",
        "allOf",
        "anyOf",
        "contains",
        "contentSchema",
        "else",
        "if",
        "items",
        "not",
        "oneOf",
        "prefixItems",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
# JSON Schema keywords whose value maps names to schemas.
_SCHEMA_MAP_KEYWORDS = frozenset({"dependencies", "dependentSchemas", "patternProperties", "properties"})

_current_user: contextvars.ContextVar[User | None] = contextvars.ContextVar("_mcp_current_user", default=None)

_TOOL_NAME_INVALID = re.compile(r"[^a-zA-Z0-9_.\-]+")
_TOOL_PAGE_SIZE = 50
_GENERIC_INPUT_SCHEMA: dict[str, Any] = {"type": "object", "additionalProperties": True}


def clean_tool_name(name: str) -> str:
    """Normalize an assistant name to an MCP tool name (letters, digits, `_-.`, max 128)."""
    cleaned = _TOOL_NAME_INVALID.sub("_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    if not cleaned:
        cleaned = "assistant"
    return cleaned[:128]


def short_assistant_suffix(assistant_id: str) -> str:
    """Short stable suffix from ``assistant_id`` for collision disambiguation."""
    compact = assistant_id.replace("-", "")
    cleaned = clean_tool_name(compact)
    return (cleaned or compact)[:8]


def _fit_tool_name(base: str, *parts: str) -> str:
    """Join ``base`` with ``parts`` under ``_``, truncating ``base`` so the result fits 128 chars."""
    suffix = "_".join(parts)
    budget = 128 - 1 - len(suffix)
    if budget < 1:
        # Extremely long counters are still unique via ``parts``; keep a one-char stem.
        budget = 1
        suffix = suffix[-(128 - 2) :]
    stem = base[:budget].rstrip("._-") or "a"
    return f"{stem}_{suffix}"


def tool_name_for_assistant(
    assistant: Assistant,
    taken: set[str],
    *,
    counters: dict[tuple[str, int], int] | None = None,
) -> str:
    """Assign a tool name; on collision append a short ``assistant_id`` suffix."""
    base = clean_tool_name(assistant.name)
    if base not in taken:
        return base
    suffix = short_assistant_suffix(assistant.assistant_id)
    candidate = _fit_tool_name(base, suffix)
    if candidate not in taken:
        return candidate
    # Share ``counters`` across one naming pass: it skips numbers already seen taken for a
    # prefix, so N colliding assistants cost O(N) instead of O(N^2). Names stay identical.
    counters = {} if counters is None else counters
    n = 2
    while True:
        digits = str(n)
        numbered = _fit_tool_name(base, suffix, digits)
        key = (numbered[: -len(digits)], len(digits))
        resume = counters.get(key, n)
        if resume > n:
            n = resume
            continue
        if numbered not in taken:
            counters[key] = n
            return numbered
        counters[key] = n + 1
        n += 1


def parse_tools_cursor(cursor: str | None) -> int:
    """Parse ``tools/list`` cursor as a non-negative offset string."""
    if cursor is None or cursor == "":
        return 0
    try:
        offset = int(cursor)
    except ValueError as exc:
        raise _invalid_params("cursor must be a non-negative integer string") from exc
    if offset < 0:
        raise _invalid_params("cursor must be a non-negative integer string")
    return offset


def _drop_header_annotations(schema: Any) -> Any:
    """Remove ``x-mcp-header`` from a schema; it asks clients to send a header ``/mcp`` does not check.

    Only subschemas are searched, so a property with that name and literal data that contains it stay.
    """
    if isinstance(schema, list):
        return [_drop_header_annotations(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "x-mcp-header":
            continue
        if key in _SCHEMA_KEYWORDS:
            cleaned[key] = _drop_header_annotations(value)
        elif key in _SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
            cleaned[key] = {name: _drop_header_annotations(child) for name, child in value.items()}
        else:
            cleaned[key] = value
    return cleaned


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

    resolved = _drop_header_annotations(_resolve(root, frozenset()))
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
    if isinstance(detail, list | dict):
        return json.dumps(detail)
    return "Request not allowed"


def _mcp_error(code: int, message: str) -> MCPError:
    if _SDK_V2:
        return MCPError(code, message)  # ty: ignore[invalid-argument-type, too-many-positional-arguments]
    return MCPError(mcp_types.ErrorData(code=code, message=message))


def _invalid_params(message: str) -> MCPError:
    return _mcp_error(INVALID_PARAMS, message)


def _internal_error() -> MCPError:
    return _mcp_error(INTERNAL_ERROR, "Internal error")


async def _guarded[T](operation: str, awaitable: Awaitable[T]) -> T:
    """Map HTTP 4xx → INVALID_PARAMS; keep MCPError; log everything else as INTERNAL_ERROR."""
    try:
        return await awaitable
    except MCPError:
        raise
    except HTTPException as exc:
        if 400 <= exc.status_code < 500:
            raise _invalid_params(_http_detail_message(exc.detail)) from exc
        logger.exception("mcp_http_error", operation=operation, status=exc.status_code)
        raise _internal_error() from exc
    except Exception:
        logger.exception("mcp_internal_error", operation=operation)
        raise _internal_error()


def _origin_allowed(origin: str | None, allowed_origins: Sequence[str], allow_origin_regex: str | None) -> bool:
    """Allow missing Origin, configured CORS origins/regex, and loopback hosts."""
    if origin is None or origin == "":
        return True
    if "*" in allowed_origins or origin in allowed_origins:
        return True
    if allow_origin_regex is not None:
        try:
            if re.fullmatch(allow_origin_regex, origin) is not None:
                return True
        except re.error:
            logger.warning("mcp_invalid_origin_regex", pattern=allow_origin_regex)
    try:
        host = (urlparse(origin).hostname or "").lower()
    except ValueError:
        return False
    return host in {"localhost", "127.0.0.1", "::1"}


def cors_origin_settings(cors_config: CorsConfig | None) -> tuple[list[str], str | None]:
    """Origins ``/mcp`` accepts besides loopback: only those the config names explicitly."""
    # The CORS default of "*" would switch off the Origin check that guards against DNS rebinding.
    if cors_config:
        return [str(o) for o in cors_config.get("allow_origins", [])], cors_config.get("allow_origin_regex")
    return [], None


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


async def _fetch_assistants_page(service: AssistantService, *, offset: int, limit: int) -> list[Assistant]:
    # Oldest-first so a newly created duplicate name does not steal the plain tool name.
    request = AssistantSearchRequest(
        limit=limit,
        offset=offset,
        sort_by="created_at",
        sort_order="asc",
    )
    return await service.search_assistants(
        request,
        sort_column=AssistantORM.created_at,
        sort_asc=True,
    )


async def _fetch_assistants_up_to(service: AssistantService, *, limit: int) -> list[Assistant]:
    """Fetch assistants from offset 0 through ``limit`` (for naming context)."""
    if limit <= 0:
        return []
    out: list[Assistant] = []
    offset = 0
    while offset < limit:
        batch_size = min(100, limit - offset)
        batch = await _fetch_assistants_page(service, offset=offset, limit=batch_size)
        out.extend(batch)
        if len(batch) < batch_size:
            break
        offset += batch_size
    return out


async def _tools_from_assistants(
    assistants: Sequence[Assistant],
    service: AssistantService,
    *,
    taken: set[str],
    counters: dict[tuple[str, int], int],
) -> list[mcp_types.Tool]:
    tools: list[mcp_types.Tool] = []
    for assistant in assistants:
        name = tool_name_for_assistant(assistant, taken, counters=counters)
        # Reserve before schema lookup so list/call naming stays aligned when schema fails.
        taken.add(name)
        schema = await _input_schema_for_assistant(service, assistant)
        if schema is None:
            logger.warning(
                "mcp_skip_assistant_without_schema",
                assistant_id=assistant.assistant_id,
                name=assistant.name,
            )
            continue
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
    maker = _get_session_maker()
    async with maker() as session:
        service = AssistantService(session, user, get_langgraph_service())
        prior = await _fetch_assistants_up_to(service, limit=offset)
        page = await _fetch_assistants_page(service, offset=offset, limit=_TOOL_PAGE_SIZE)
        taken: set[str] = set()
        counters: dict[tuple[str, int], int] = {}
        for assistant in prior:
            taken.add(tool_name_for_assistant(assistant, taken, counters=counters))
        tools = await _tools_from_assistants(page, service, taken=taken, counters=counters)
        next_cursor = str(offset + _TOOL_PAGE_SIZE) if len(page) >= _TOOL_PAGE_SIZE else None
        return mcp_types.ListToolsResult(tools=tools, nextCursor=next_cursor)


async def _resolve_assistant_for_tool(service: AssistantService, tool_name: str) -> Assistant:
    """Find the assistant that list would expose under ``tool_name`` (same naming rules)."""
    taken: set[str] = set()
    counters: dict[tuple[str, int], int] = {}
    offset = 0
    while True:
        batch = await _fetch_assistants_page(service, offset=offset, limit=100)
        for assistant in batch:
            name = tool_name_for_assistant(assistant, taken, counters=counters)
            taken.add(name)
            if name == tool_name:
                return assistant
        if len(batch) < 100:
            break
        offset += 100
    raise _invalid_params(f"Unknown tool '{tool_name}'")


def _map_wait_body(body: dict[str, Any]) -> mcp_types.CallToolResult:
    """Map ``run_result_body`` / wait JSON into an MCP tool result."""
    error = body.get(ERROR_KEY)
    if isinstance(error, dict):
        name = str(error.get("error") or "Error")
        message = str(error.get("message") or "Run failed")
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text=json.dumps({"error": name, "message": message}))],
            isError=True,
        )
    if "__interrupt__" in body:
        text = json.dumps(
            {
                "message": "Tool paused for human input",
                "interrupts": body.get("__interrupt__"),
            }
        )
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text=text)],
            isError=True,
        )
    return mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text=json.dumps(body))],
        isError=False,
    )


async def _consume_wait_body(response: Any) -> dict[str, Any]:
    chunks: list[bytes] = []
    iterator = response.body_iterator
    try:
        async for chunk in iterator:
            if isinstance(chunk, bytes):
                chunks.append(chunk)
            else:
                chunks.append(bytes(chunk))
    finally:
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            await aclose()
    raw = b"".join(chunks).strip()
    if not raw:
        return {ERROR_KEY: {"error": "EmptyResponse", "message": "Wait returned an empty body"}}
    return json.loads(raw)


async def _call_tool_for_user(user: User, tool_name: str, arguments: dict[str, Any] | None) -> mcp_types.CallToolResult:
    maker = _get_session_maker()
    async with maker() as session:
        service = AssistantService(session, user, get_langgraph_service())
        assistant = await _resolve_assistant_for_tool(service, tool_name)

    # Session closed before the long wait — same pattern as wait_for_run.
    request = RunCreate(assistant_id=assistant.assistant_id, input=arguments or {})
    thread_id = str(uuid4())
    try:
        response = await wait_for_run(thread_id, request, user)
        body = await _consume_wait_body(response)
        return _map_wait_body(body)
    finally:
        try:
            await delete_thread_by_id(thread_id, user.identity)
        except _CLEANUP_ERRORS:
            logger.exception("mcp_thread_cleanup_failed", thread_id=thread_id)


def _require_user() -> User:
    user = _current_user.get()
    if user is None:
        raise _invalid_params("Authentication required")
    return user


async def _handle_list_tools(params: mcp_types.PaginatedRequestParams | None) -> mcp_types.ListToolsResult:
    cursor = params.cursor if params is not None else None
    return await _guarded("tools/list", _list_tools_for_user(_require_user(), cursor=cursor))


async def _handle_call_tool(params: mcp_types.CallToolRequestParams) -> mcp_types.CallToolResult:
    return await _guarded("tools/call", _call_tool_for_user(_require_user(), params.name, params.arguments))


def _build_mcp_server() -> Server:
    if _SDK_V2:

        async def _on_list_tools(
            _ctx: Any, params: mcp_types.PaginatedRequestParams | None
        ) -> mcp_types.ListToolsResult:
            return await _handle_list_tools(params)

        async def _on_call_tool(_ctx: Any, params: mcp_types.CallToolRequestParams) -> mcp_types.CallToolResult:
            return await _handle_call_tool(params)

        # Without get_tool_input_schema the SDK pages through tools/list before every tools/call
        # to check mirrored headers. inline_json_schema advertises none, so there is nothing to check.
        return Server(
            "aegra",
            on_list_tools=_on_list_tools,  # ty: ignore[unknown-argument]
            on_call_tool=_on_call_tool,  # ty: ignore[unknown-argument]
            get_tool_input_schema=lambda _name: None,  # ty: ignore[unknown-argument]
        )

    server: Server = Server("aegra")

    @server.list_tools()
    async def _list_tools(req: mcp_types.ListToolsRequest) -> mcp_types.ListToolsResult:
        return await _handle_list_tools(req.params)

    async def _call_tool_handler(req: mcp_types.CallToolRequest) -> mcp_types.ServerResult:
        return mcp_types.ServerResult(await _handle_call_tool(req.params))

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

    def __init__(
        self,
        session_manager: StreamableHTTPSessionManager,
        *,
        allowed_origins: Sequence[str],
        allow_origin_regex: str | None,
    ) -> None:
        self._session_manager = session_manager
        self._allowed_origins = list(allowed_origins)
        self._allow_origin_regex = allow_origin_regex

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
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
        if not _origin_allowed(origin, self._allowed_origins, self._allow_origin_regex):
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


def mount_mcp(app: FastAPI, *, cors_config: CorsConfig | None = None) -> None:
    """Register the MCP streamable HTTP endpoint at ``/mcp`` (no slash redirect)."""
    if cors_config is None:
        http_cfg = load_http_config() or {}
        raw_cors = http_cfg.get("cors")
        cors_config = raw_cors if isinstance(raw_cors, dict) else None
    allowed_origins, allow_origin_regex = cors_origin_settings(cors_config)

    session_manager = StreamableHTTPSessionManager(
        app=_build_mcp_server(),
        json_response=True,
        stateless=True,
        max_request_body_size=4_194_304,
    )
    mcp_asgi = _McpASGIApp(
        session_manager,
        allowed_origins=allowed_origins,
        allow_origin_regex=allow_origin_regex,
    )
    # Route (not Mount) so POST /mcp does not 307-redirect to /mcp/ and drop Authorization.
    app.router.routes.append(McpRoute(mcp_asgi, session_manager.run))
    logger.info("mcp_mounted", transport="streamable-http", tools="assistants")
