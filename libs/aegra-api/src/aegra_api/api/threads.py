"""Thread endpoints for Agent Protocol"""

import asyncio
import contextlib
import json
import warnings
from collections.abc import Collection
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import quote
from uuid import uuid4

import anyio
import structlog
from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from sqlalchemy import or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer
from sse_starlette import EventSourceResponse

from aegra_api.core.active_runs import active_runs
from aegra_api.core.auth_deps import auth_dependency, get_current_user
from aegra_api.core.auth_filters import build_metadata_filter
from aegra_api.core.auth_handlers import build_auth_context, handle_event
from aegra_api.core.auth_scope import ensure_thread_visible
from aegra_api.core.database import db_manager
from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.core.orm import ThreadTTL as ThreadTTLORM
from aegra_api.core.orm import _get_session_maker, get_session
from aegra_api.core.sse import get_sse_headers, make_sse_response, sse_to_bytes
from aegra_api.models import (
    Thread,
    ThreadCheckpoint,
    ThreadCheckpointPostRequest,
    ThreadCreate,
    ThreadHistoryRequest,
    ThreadList,
    ThreadPruneRequest,
    ThreadPruneResponse,
    ThreadSearchItem,
    ThreadSearchRequest,
    ThreadState,
    ThreadStateUpdate,
    ThreadStateUpdateResponse,
    ThreadSummary,
    ThreadTTLSpec,
    ThreadUpdate,
    User,
)
from aegra_api.models.errors import CONFLICT, NOT_FOUND, SSE_RESPONSE, AgentProtocolError
from aegra_api.models.search_limit import effective_search_limit
from aegra_api.services.run_status import interrupt_run_before_delete, store_thread_values
from aegra_api.services.streaming_service import streaming_service
from aegra_api.services.thread_state_service import ThreadStateService
from aegra_api.services.thread_stream import (
    THREAD_STREAM_MODES,
    ThreadStream,
    ThreadStreamRun,
    ThreadStreamRunLister,
    publish_state_update,
)
from aegra_api.services.thread_ttl import get_thread_ttl_config, prune_expired_threads_for_user, prune_threads_by_id
from aegra_api.utils.json_path import ExtractPath, parse_extract_path, resolve_extract_path
from aegra_api.utils.jsonb import jsonb_patch, jsonb_shallow_merge
from aegra_api.utils.run_utils import checkpoint_coordinates

router = APIRouter(tags=["Threads"], dependencies=auth_dependency)
logger = structlog.getLogger(__name__)

thread_state_service = ThreadStateService()


async def _get_thread_graph_id(thread_id: str, user: User) -> str | None:
    """Resolve graph_id via a short-lived session, so the caller's checkpoint ops hold no pool connection."""
    maker = _get_session_maker()
    async with maker() as session:
        stmt = select(ThreadORM).where(ThreadORM.thread_id == thread_id, ThreadORM.user_id == user.identity)
        thread = await session.scalar(stmt)
        if not thread:
            raise HTTPException(404, f"Thread '{thread_id}' not found")
        thread_metadata = thread.metadata_json or {}
        return thread_metadata.get("graph_id")


# --- Sort resolution for /threads/search ---

_ALLOWED_SORT_FIELDS: frozenset[str] = frozenset({"created_at", "updated_at", "thread_id", "status"})
_DEFAULT_SORT_FIELD = "created_at"
_DEFAULT_SORT_ASC = False


def _resolve_sort(request: ThreadSearchRequest) -> tuple[Any, bool]:
    """Resolve (ORM column, is_ascending) for /threads/search.

    Precedence: SDK-style ``sort_by`` (Pydantic-validated against the column
    Literal) wins over the legacy ``order_by`` string. ``order_by`` stays
    permissive — unknown columns or malformed input silently fall back to the
    default (``created_at DESC``) — to preserve backward compatibility.
    """
    if request.sort_by:
        column = getattr(ThreadORM, request.sort_by)
        asc = (request.sort_order or "desc").lower() == "asc"
        return column, asc

    # order_by is marked deprecated on the Pydantic Field for OpenAPI; the
    # access-site warning is meant for callers, not for the handler honouring
    # the field — suppress it here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        legacy = request.order_by

    if legacy:
        parts = legacy.strip().split()
        if parts and parts[0].lower() in _ALLOWED_SORT_FIELDS:
            asc = len(parts) > 1 and parts[1].lower() == "asc"
            return getattr(ThreadORM, parts[0].lower()), asc

    return getattr(ThreadORM, _DEFAULT_SORT_FIELD), _DEFAULT_SORT_ASC


# --- Helper for safe ORM -> Pydantic conversion (Test/Mock compatible) ---


def _serialize_thread_summary(thread_orm: ThreadORM, default_metadata: dict[str, Any] | None = None) -> ThreadSummary:
    """
    Safely converts ThreadORM to ThreadSummary model using dictionary construction.
    This handles None values and MagicMocks that appear in tests, preventing
    Pydantic V2 ValidationErrors.
    """

    def _coerce_str(val: Any, default: str) -> str:
        try:
            s = str(val)
            # Handle MagicMock objects in tests converting to strings like "<MagicMock...>"
            return default if "MagicMock" in s else s
        except Exception:
            return default

    def _coerce_dict(val: Any, default: dict[str, Any]) -> dict[str, Any]:
        if val is None:
            return default
        if isinstance(val, dict):
            return val
        # Try to convert dict-like objects (mocks)
        with contextlib.suppress(Exception):
            if hasattr(val, "items"):
                return dict(val.items())  # type: ignore[attr-defined]
        return default

    # 1. ID
    t_id = _coerce_str(getattr(thread_orm, "thread_id", None), "unknown")

    # 2. Status
    status = _coerce_str(getattr(thread_orm, "status", "idle"), "idle")

    # 3. User ID
    u_id = _coerce_str(getattr(thread_orm, "user_id", ""), "")

    # 4. Metadata (map metadata_json -> metadata)
    # Use provided default if ORM is None (e.g. during creation before refresh)
    meta_source = getattr(thread_orm, "metadata_json", None)
    if meta_source is None and default_metadata is not None:
        meta_source = default_metadata
    metadata = _coerce_dict(meta_source, {})

    # 5. Timestamps (Default to NOW if None/Mock fails)
    c_at = getattr(thread_orm, "created_at", None)
    if not isinstance(c_at, datetime):
        c_at = datetime.now(UTC)

    u_at = getattr(thread_orm, "updated_at", None)
    if not isinstance(u_at, datetime):
        u_at = datetime.now(UTC)

    # Validate from dict (more robust than validate(orm_obj) for partial mocks)
    return ThreadSummary.model_validate(
        {
            "thread_id": t_id,
            "status": status,
            "metadata": metadata,
            "user_id": u_id,
            "created_at": c_at,
            "updated_at": u_at,
        }
    )


# Every route returning a Thread includes the cached state; it reads the row under the caller's
# user_id after the route's own auth action (create, read, update or search) has run.
def _serialize_thread(thread_orm: ThreadORM, default_metadata: dict[str, Any] | None = None) -> Thread:
    values = getattr(thread_orm, "values_json", None)
    interrupts = getattr(thread_orm, "interrupts_json", None)
    return Thread.model_validate(
        {
            **_serialize_thread_summary(thread_orm, default_metadata).model_dump(),
            "values": values if isinstance(values, dict) else None,
            "interrupts": interrupts if isinstance(interrupts, dict) else {},
        }
    )


# --- select / extract for /threads/search ---

_STATE_COLUMNS: dict[str, Any] = {"values": ThreadORM.values_json, "interrupts": ThreadORM.interrupts_json}


def _state_fields_needed(request: ThreadSearchRequest, extract_paths: dict[str, ExtractPath] | None) -> set[str]:
    """The cached state fields (values, interrupts) the response reads, so the rest stay unloaded."""
    if request.select is None:
        return set(_STATE_COLUMNS)
    roots = {root for root, _ in (extract_paths or {}).values()}
    return (set(request.select) | roots) & set(_STATE_COLUMNS)


def _project_thread(
    thread_orm: ThreadORM,
    request: ThreadSearchRequest,
    state_fields: set[str],
    extract_paths: dict[str, ExtractPath] | None,
) -> dict[str, Any]:
    """One search result with only the selected fields, plus `extracted` when the request has `extract`."""
    full = _serialize_thread_summary(thread_orm).model_dump()
    if "values" in state_fields:
        values = getattr(thread_orm, "values_json", None)
        full["values"] = values if isinstance(values, dict) else None
    if "interrupts" in state_fields:
        interrupts = getattr(thread_orm, "interrupts_json", None)
        full["interrupts"] = interrupts if isinstance(interrupts, dict) else {}

    item = dict(full) if request.select is None else {name: full[name] for name in request.select}
    if extract_paths is not None:
        item["extracted"] = {alias: resolve_extract_path(full, path) for alias, path in extract_paths.items()}
    return item


# --- Endpoints ---


def _resolve_ttl_row(thread_id: str, requested: ThreadTTLSpec | None) -> ThreadTTLORM | None:
    """Build the thread_ttl row for a new thread, or None when TTL doesn't apply.

    Server config supplies defaults; a request-level ttl overrides per field.
    Without server config, an explicit request must carry default_ttl.
    """
    config = get_thread_ttl_config()
    if config is None and requested is None:
        return None

    requested_ttl = requested.default_ttl if requested else None
    requested_strategy = requested.strategy if requested else None

    if config is not None:
        ttl_minutes = requested_ttl if requested_ttl is not None else config.default_ttl
        strategy = requested_strategy or config.strategy
    else:
        if requested_ttl is None:
            raise HTTPException(422, "ttl.default_ttl is required when no server-side TTL default is configured")
        ttl_minutes = requested_ttl
        strategy = requested_strategy or "delete"

    now = datetime.now(UTC)
    return ThreadTTLORM(
        thread_id=thread_id,
        strategy=strategy,
        ttl_minutes=ttl_minutes,
        created_at=now,
        expires_at=now + timedelta(minutes=ttl_minutes),
    )


@router.post("/threads", response_model=Thread, responses={**CONFLICT})
async def create_thread(
    request: ThreadCreate,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Thread:
    """Create a new conversation thread.

    Threads hold conversation state and checkpoint history. Provide a
    `thread_id` for idempotent creation, or let the server generate one.
    Set `if_exists` to `"do_nothing"` to return the existing thread when the
    ID already exists instead of raising a 409 conflict.
    """
    # Authorization check
    ctx = build_auth_context(user, "threads", "create")
    value = request.model_dump()
    filters = await handle_event(ctx, value)

    # If handler modified metadata, update request
    if filters and "metadata" in filters:
        handler_meta = filters["metadata"]
        if isinstance(handler_meta, dict):
            request.metadata = {**(request.metadata or {}), **handler_meta}
    elif value.get("metadata"):
        # Handler may have modified value dict directly
        handler_meta = value["metadata"]
        if isinstance(handler_meta, dict):
            request.metadata = {**(request.metadata or {}), **handler_meta}

    thread_id = request.thread_id or str(uuid4())
    # Resolve before the insert so an invalid ttl request 422s without DB work.
    ttl_row = _resolve_ttl_row(thread_id, request.ttl)

    metadata = request.metadata or {}
    # Always enforce owner from authenticated user
    metadata["owner"] = user.identity
    # Preserve client-provided values; only set defaults if missing.
    metadata.setdefault("assistant_id", None)
    metadata.setdefault("graph_id", None)
    metadata.setdefault("thread_name", "")

    # Insert first and let the primary key arbitrate. A SELECT-then-INSERT lets
    # two concurrent requests for the same thread_id both miss the SELECT and
    # then collide on thread_pkey, and the loser's UniqueViolationError escapes
    # as a 500 instead of honouring if_exists.
    insert_stmt = (
        pg_insert(ThreadORM)
        .values(
            thread_id=thread_id,
            status="idle",
            metadata_json=metadata,
            user_id=user.identity,
        )
        .on_conflict_do_nothing(index_elements=["thread_id"])
        .returning(ThreadORM)
    )
    created = (await session.scalars(insert_stmt)).first()
    # Same transaction as the thread insert: thread + ttl commit atomically.
    # Conflict path skips — an idempotent re-create must not touch the incumbent's TTL.
    if created is not None and ttl_row is not None:
        session.add(ttl_row)
    await session.commit()

    if created is not None:
        # Pass metadata explicitly in case the returned row is a partial mock
        return _serialize_thread(created, default_metadata=metadata)

    # Nothing inserted, so the ID is taken. This read stays scoped to the caller
    # while thread_pkey is global, so an incumbent owned by someone else is
    # deliberately not found here and falls through to the conflict below rather
    # than being adopted.
    existing = await session.scalar(
        select(ThreadORM).where(
            ThreadORM.thread_id == thread_id,
            ThreadORM.user_id == user.identity,
        )
    )

    if existing is not None and request.if_exists == "do_nothing":
        return _serialize_thread(existing)

    raise HTTPException(409, f"Thread '{thread_id}' already exists")


@router.get("/threads", response_model=ThreadList)
async def list_threads(
    user: User = Depends(get_current_user), session: AsyncSession = Depends(get_session)
) -> ThreadList:
    """List all threads owned by the authenticated user.

    Returns every thread without filtering or state values. Use the search
    endpoint for filtered, paginated queries that include each thread's values.
    """
    # Authorization check (search action for listing)
    ctx = build_auth_context(user, "threads", "search")
    value = {}
    filters = await handle_event(ctx, value)

    # Unpaginated, so the cached state stays unloaded; raiseload makes an accidental read fail loudly.
    stmt = (
        select(ThreadORM)
        .where(ThreadORM.user_id == user.identity)
        .options(defer(ThreadORM.values_json, raiseload=True), defer(ThreadORM.interrupts_json, raiseload=True))
    )
    auth_filter = build_metadata_filter(ThreadORM.metadata_json, filters)
    if auth_filter is not None:
        stmt = stmt.where(auth_filter)
    result = await session.scalars(stmt)
    rows = result.all()

    # Use safe serialization
    user_threads = [_serialize_thread_summary(t) for t in rows]
    return ThreadList(threads=user_threads, total=len(user_threads))


@router.get("/threads/{thread_id}", response_model=Thread, responses={**NOT_FOUND})
async def get_thread(
    thread_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Thread:
    """Get a thread by its ID.

    Returns 404 if the thread does not exist or does not belong to the
    authenticated user.
    """
    # Authorization check
    ctx = build_auth_context(user, "threads", "read")
    value = {"thread_id": thread_id}
    filters = await handle_event(ctx, value)

    stmt = select(ThreadORM).where(ThreadORM.thread_id == thread_id, ThreadORM.user_id == user.identity)
    # A by-id lookup must honor the same filter as search, or a handler that
    # scopes listings still leaks the row to anyone who knows the id.
    auth_filter = build_metadata_filter(ThreadORM.metadata_json, filters)
    if auth_filter is not None:
        stmt = stmt.where(auth_filter)
    thread = await session.scalar(stmt)
    if not thread:
        raise HTTPException(404, f"Thread '{thread_id}' not found")

    return _serialize_thread(thread)


@router.patch("/threads/{thread_id}", response_model=Thread, responses={**NOT_FOUND})
async def update_thread(
    thread_id: str,
    request: ThreadUpdate,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Thread:
    """Update a thread's metadata.

    Merges the provided metadata with the existing metadata (shallow merge).
    """
    # Authorization check
    ctx = build_auth_context(user, "threads", "update")
    value = {**request.model_dump(), "thread_id": thread_id}
    filters = await handle_event(ctx, value)

    # If handler modified metadata, update request
    if value.get("metadata"):
        handler_meta = value["metadata"]
        if isinstance(handler_meta, dict):
            request.metadata = {**(request.metadata or {}), **handler_meta}

    # This read is the 404 probe and the ownership check; the merge below does
    # not read the column into Python, so it cannot lose a concurrent writer's
    # keys no matter how long this request takes.
    conditions = [ThreadORM.thread_id == thread_id, ThreadORM.user_id == user.identity]
    auth_filter = build_metadata_filter(ThreadORM.metadata_json, filters)
    if auth_filter is not None:
        conditions.append(auth_filter)
    thread = await session.scalar(select(ThreadORM).where(*conditions))

    if not thread:
        raise HTTPException(404, f"Thread '{thread_id}' not found")

    values: dict[str, Any] = {"updated_at": datetime.now(UTC)}
    if request.metadata:
        values["metadata_json"] = jsonb_shallow_merge(
            ThreadORM.metadata_json, jsonb_patch(request.metadata, "metadata_patch")
        )

    result = await session.execute(
        update(ThreadORM)
        .where(*conditions)
        .values(**values)
        .returning(ThreadORM.thread_id)
        .execution_options(synchronize_session=False)
    )
    if result.scalar_one_or_none() is None:
        raise HTTPException(404, f"Thread '{thread_id}' not found")

    await session.commit()
    await session.refresh(thread)

    return _serialize_thread(thread)


async def _publish_thread_state(graph: Any, config: dict[str, Any], thread_id: str, user: User) -> None:
    """Send the updated state to the thread's open streams as ``state_update``.

    Best effort: the update is already saved, so a failure here only logs.
    ``config`` is the plain thread config, so the latest root state is sent even
    when the update targeted a subgraph namespace or an older checkpoint.
    """
    try:
        snapshot = await graph.aget_state(config)
        state = thread_state_service.convert_snapshot_to_thread_state(snapshot, thread_id)
        await publish_state_update(thread_id, state.model_dump(mode="json"), user_id=user.identity)
    except Exception:
        logger.warning("state_update publish failed", thread_id=thread_id, exc_info=True)


@router.get("/threads/{thread_id}/state", response_model=ThreadState, responses={**NOT_FOUND})
async def get_thread_state(
    thread_id: str,
    subgraphs: bool = Query(False, description="Include states from subgraphs"),
    checkpoint_ns: str | None = Query(None, description="Checkpoint namespace to scope lookup"),
    user: User = Depends(get_current_user),
) -> ThreadState:
    """Get the current state of a thread.

    Returns the latest checkpoint's values, pending next nodes, interrupt
    data, and metadata. If the thread has no associated graph yet (no runs
    executed), returns an empty state.
    """
    try:
        graph_id = await _get_thread_graph_id(thread_id, user)
        if not graph_id:
            logger.info(
                "state GET: no graph_id set for thread %s, returning empty state",
                thread_id,
            )
            empty_checkpoint = ThreadCheckpoint(
                checkpoint_id=None,
                thread_id=thread_id,
                checkpoint_ns="",
            )
            return ThreadState(
                values={},
                next=[],
                tasks=[],
                interrupts=[],
                metadata={},
                created_at=None,
                checkpoint=empty_checkpoint,
                parent_checkpoint=None,
                checkpoint_id=None,
                parent_checkpoint_id=None,
            )

        from aegra_api.services.langgraph_service import (
            create_thread_config,
            get_langgraph_service,
        )

        langgraph_service = get_langgraph_service()
        config: dict[str, Any] = create_thread_config(thread_id, user)
        if checkpoint_ns:
            config["configurable"]["checkpoint_ns"] = checkpoint_ns

        try:
            async with langgraph_service.get_graph(
                graph_id,
                config=config,
                access_context="threads.read",
                user=user,
            ) as agent:
                agent = agent.with_config(config)
                # NOTE: LangGraph only exposes subgraph checkpoints while the run is
                # interrupted. See https://docs.langchain.com/oss/python/langgraph/use-subgraphs#view-subgraph-state
                state_snapshot = await agent.aget_state(config, subgraphs=subgraphs)

                if not state_snapshot:
                    logger.info(
                        "state GET: no checkpoint found for thread %s (checkpoint_ns=%s)",
                        thread_id,
                        checkpoint_ns,
                    )
                    raise HTTPException(404, f"No state found for thread '{thread_id}'")

                thread_state = thread_state_service.convert_snapshot_to_thread_state(
                    state_snapshot, thread_id, subgraphs=subgraphs
                )

                logger.debug(
                    "state GET: thread_id=%s checkpoint_id=%s subgraphs=%s checkpoint_ns=%s",
                    thread_id,
                    thread_state.checkpoint.checkpoint_id,
                    subgraphs,
                    checkpoint_ns,
                )

                return thread_state
        except HTTPException:
            raise
        except Exception as e:
            logger.exception("Failed to retrieve latest state for thread '%s'", thread_id)
            raise HTTPException(500, f"Failed to retrieve thread state: {str(e)}") from e

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unexpected error retrieving latest state for thread '%s'", thread_id)
        raise HTTPException(500, f"Error retrieving thread state: {str(e)}") from e


@router.post("/threads/{thread_id}/state", responses={**NOT_FOUND})
async def update_thread_state(
    thread_id: str,
    request: ThreadStateUpdate,
    user: User = Depends(get_current_user),
) -> ThreadState | ThreadStateUpdateResponse:
    """Update thread state or retrieve it via POST.

    When `values` is provided, creates a new checkpoint with the updated state.
    Use `as_node` to attribute the update to a specific graph node. When
    `values` is null AND `as_node` is not provided, this endpoint acts as a
    POST-based alternative to the GET state endpoint (useful when passing
    complex checkpoint/subgraph parameters in the request body).

    When `values` is null AND `as_node` is provided (e.g. ``as_node="__copy__"``
    as LangGraph Studio sends for "Re-run from here"), this creates a new
    checkpoint derived from the supplied ``checkpoint_id`` without applying
    any state change — used to anchor a subsequent run as a fork of that
    checkpoint rather than of the thread's latest state.
    """
    # GET-shim only fires when body has no mutation or checkpoint targeting.
    if request.values is None and request.as_node is None and request.checkpoint_id is None and not request.checkpoint:
        # The route authorizes as threads.update, whose returned dict is not a filter, so authorize the read here.
        filters = await handle_event(build_auth_context(user, "threads", "read"), {"thread_id": thread_id})
        await ensure_thread_visible(thread_id, user, filters)
        return await get_thread_state(
            thread_id=thread_id,
            subgraphs=request.subgraphs or False,
            checkpoint_ns=request.checkpoint_ns,
            user=user,
        )

    try:
        graph_id = await _get_thread_graph_id(thread_id, user)
        if not graph_id:
            raise HTTPException(
                400,
                f"Thread '{thread_id}' has no associated graph. Cannot update state.",
            )

        from aegra_api.services.langgraph_service import (
            create_thread_config,
            get_langgraph_service,
        )

        langgraph_service = get_langgraph_service()
        config: dict[str, Any] = create_thread_config(thread_id, user)

        if request.checkpoint_id:
            config["configurable"]["checkpoint_id"] = request.checkpoint_id
        if request.checkpoint:
            config["configurable"].update(checkpoint_coordinates(request.checkpoint))
        if request.checkpoint_ns:
            config["configurable"]["checkpoint_ns"] = request.checkpoint_ns

        try:
            async with langgraph_service.get_graph(
                graph_id,
                config=config,
                access_context="threads.update",
                user=user,
            ) as graph:
                # Update state using aupdate_state method
                # This creates a new checkpoint with the updated values
                agent = graph.with_config(config)

                # Handle values - can be dict or list of dicts
                update_values = request.values
                if isinstance(update_values, list):
                    # If it's a list, use the first dict or convert to dict
                    if update_values and isinstance(update_values[0], dict):
                        # Merge all dicts in the list
                        merged = {}
                        for item in update_values:
                            if isinstance(item, dict):
                                merged.update(item)
                        update_values = merged
                    else:
                        update_values = update_values[0] if update_values else None

                # Update the state using aupdate_state
                # aupdate_state signature: aupdate_state(config, values, as_node=None)
                # When as_node is not specified, the graph may try to continue execution,
                # which can fail if the state doesn't match expected graph flow.
                # We should always use as_node to prevent unwanted execution.
                try:
                    # If as_node is not provided, we need to determine a safe node to use
                    # For state updates without as_node, we'll use None which should just update state
                    # without triggering execution, but the graph may still validate the state
                    updated_config = await agent.aupdate_state(config, update_values, as_node=request.as_node)
                except Exception as update_error:
                    logger.exception(
                        "aupdate_state failed for thread %s: %s",
                        thread_id,
                        update_error,
                        exc_info=True,
                    )
                    raise

                # Extract checkpoint info from the updated config
                # aupdate_state returns the updated config dict
                if not isinstance(updated_config, dict):
                    logger.error(
                        "aupdate_state returned non-dict: %s (type: %s)",
                        updated_config,
                        type(updated_config),
                    )
                    raise HTTPException(
                        500,
                        f"Unexpected return type from aupdate_state: {type(updated_config)}",
                    )

                checkpoint_info = {
                    "checkpoint_id": updated_config.get("configurable", {}).get("checkpoint_id"),
                    "thread_id": thread_id,
                    "checkpoint_ns": updated_config.get("configurable", {}).get("checkpoint_ns", ""),
                }

                logger.info(
                    "state POST: updated state for thread %s checkpoint_id=%s",
                    thread_id,
                    checkpoint_info.get("checkpoint_id"),
                )
                # Unbound graph and thread config: the request's checkpoint_id or ns must not pin this read.
                latest_config = create_thread_config(thread_id, user)
                thread_values = await thread_state_service.read_thread_values(graph, latest_config, thread_id)
                if thread_values is not None:
                    await store_thread_values(thread_id, thread_values, user_id=user.identity)
                # After the store, so a client that reads the thread on this event gets the new values
                # unless the store failed; the event itself carries them either way.
                await _publish_thread_state(graph, latest_config, thread_id, user)

                return ThreadStateUpdateResponse(checkpoint=checkpoint_info)

        except HTTPException:
            raise
        except Exception as e:
            logger.exception("Failed to update state for thread '%s'", thread_id)
            raise HTTPException(500, f"Failed to update thread state: {str(e)}") from e

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unexpected error updating state for thread '%s'", thread_id)
        raise HTTPException(500, f"Error updating thread state: {str(e)}") from e


@router.get("/threads/{thread_id}/stream", responses={**SSE_RESPONSE, **NOT_FOUND})
async def join_thread_stream(
    thread_id: str,
    request: Request,
    *,
    stream_mode: list[str] | None = Query(
        None, description="`run_modes` (default), `lifecycle` or `state_update`; repeat it or join with commas."
    ),
    stream_modes: list[str] | None = Query(
        None, description="Same as `stream_mode`, which it overrides; the JS SDK sends both."
    ),
    last_event_id: str | None = Header(None, alias="Last-Event-ID"),
    user: User = Depends(get_current_user),
) -> EventSourceResponse:
    """Follow every run on a thread over one SSE connection.

    Runs started from anywhere (another tab, device or a cron) stream here as
    they run, which is how a client notices work it didn't start. The
    connection stays open between runs, with an SSE keepalive comment every
    ``KEEPALIVE_INTERVAL_SECS``, until the client closes it.

    ``stream_mode`` picks what is sent, as on the LangGraph Agent Server:

    - ``run_modes`` (default): every event of every run.
    - ``lifecycle``: a ``metadata`` event when a run starts (``run_id``,
      ``attempt``), an ``interrupts`` event naming the interrupts a run
      answers (``run_id``, ``answered``), and ``metadata`` with
      ``status: "run_done"`` when it ends, whatever the outcome.
    - ``state_update``: the thread state after ``POST /threads/{thread_id}/state``.

    Without ``Last-Event-ID``, runs in progress are sent from now on and
    later runs from their start. With it, everything after that id still in
    the replay window is sent first. If a run after the id has no events
    left, a ``gap`` event tells the client to read the thread again.
    ``state_update`` events are live only and carry no id.
    """
    modes = _requested_thread_stream_modes(stream_modes or stream_mode or [])
    cursor = _parse_thread_stream_cursor(last_event_id)

    maker = _get_session_maker()
    async with maker() as session:
        owned = await session.scalar(
            select(ThreadORM.thread_id).where(ThreadORM.thread_id == thread_id, ThreadORM.user_id == user.identity)
        )
    if owned is None:
        raise HTTPException(404, f"Thread '{thread_id}' not found")

    stream = ThreadStream(
        thread_id,
        user_id=user.identity,
        stream_modes=modes,
        list_runs=_thread_stream_run_lister(thread_id, user),
        last_event_id=cursor,
    )
    await stream.open()
    # Clients reconnect to Location as is, so it keeps the request's query. The raw one: request.url
    # is built from the decoded path, where a "?" in the thread id would start the query.
    raw_query = request.scope["query_string"].decode("latin-1")
    query = f"?{raw_query}" if raw_query else ""
    return make_sse_response(
        sse_to_bytes(stream.stream()),
        headers={**get_sse_headers(), "Location": f"/threads/{quote(thread_id, safe='')}/stream{query}"},
    )


def _requested_thread_stream_modes(values: list[str]) -> list[str]:
    """The stream modes asked for, ``run_modes`` when none; 422 for an unknown one.

    The JS SDK sends both ``stream_mode`` (once per mode) and ``stream_modes``
    (comma-joined); SDKs before 1.12 sent one JSON array.
    """
    modes: list[str] = []
    for value in values:
        items: Any = value
        with contextlib.suppress(ValueError):
            items = json.loads(value)
        for item in items if isinstance(items, list) else [items]:
            modes.extend(mode.strip() for mode in str(item).split(",") if mode.strip())
    for mode in modes:
        if mode not in THREAD_STREAM_MODES:
            raise HTTPException(422, f"Invalid stream mode: {mode}")
    return modes or ["run_modes"]


def _parse_thread_stream_cursor(last_event_id: str | None) -> int | None:
    """``Last-Event-ID`` as the integer ids this stream sends.

    ``-``, ``0-0`` or a value of 0 or below replays from the start of the
    replay window; an empty header is the same as none.
    """
    value = (last_event_id or "").strip()
    if not value:
        return None
    if value in ("-", "0-0"):
        return 0
    try:
        return max(int(value), 0)
    except ValueError:
        raise HTTPException(422, "Invalid Last-Event-ID: must be an id this stream sent") from None


def _thread_stream_run_lister(thread_id: str, user: User) -> ThreadStreamRunLister:
    """The thread's runs, oldest first, user-scoped: new ones since ``created_after`` and ``run_ids``.

    Each poll opens a short-lived session so the stream holds no pool
    connection for its lifetime (#423).
    """

    async def list_runs(created_after: datetime | None, run_ids: Collection[str]) -> list[ThreadStreamRun]:
        query = select(RunORM.run_id, RunORM.status, RunORM.created_at, RunORM.updated_at).where(
            RunORM.thread_id == thread_id, RunORM.user_id == user.identity
        )
        if created_after is not None:
            query = query.where(or_(RunORM.created_at >= created_after, RunORM.run_id.in_(run_ids)))
        maker = _get_session_maker()
        # sse-starlette's anyio cancel punches through asyncio.shield (#530).
        with anyio.CancelScope(shield=True):
            async with maker() as session:
                rows = await session.execute(query.order_by(RunORM.created_at.asc()))
                return [ThreadStreamRun(*row) for row in rows.all()]

    return list_runs


@router.get("/threads/{thread_id}/state/{checkpoint_id}", response_model=ThreadState, responses={**NOT_FOUND})
async def get_thread_state_at_checkpoint(
    thread_id: str,
    checkpoint_id: str,
    subgraphs: bool | None = Query(False, description="Include states from subgraphs"),
    checkpoint_ns: str | None = Query(None, description="Checkpoint namespace to scope lookup"),
    user: User = Depends(get_current_user),
) -> ThreadState:
    """Get the thread state at a specific checkpoint.

    Use this to inspect historical state at any point in the thread's
    execution history. Returns 404 if the checkpoint does not exist.
    """
    try:
        graph_id = await _get_thread_graph_id(thread_id, user)
        if not graph_id:
            raise HTTPException(404, f"Thread '{thread_id}' has no associated graph")

        from aegra_api.services.langgraph_service import (
            create_thread_config,
            get_langgraph_service,
        )

        langgraph_service = get_langgraph_service()

        config: dict[str, Any] = create_thread_config(thread_id, user)
        config["configurable"]["checkpoint_id"] = checkpoint_id
        if checkpoint_ns:
            config["configurable"]["checkpoint_ns"] = checkpoint_ns

        try:
            async with langgraph_service.get_graph(
                graph_id,
                config=config,
                access_context="threads.read",
                user=user,
            ) as agent:
                agent = agent.with_config(config)
                state_snapshot = await agent.aget_state(config, subgraphs=subgraphs or False)

                if not state_snapshot:
                    raise HTTPException(
                        404,
                        f"No state found at checkpoint '{checkpoint_id}' for thread '{thread_id}'",
                    )

                # Convert snapshot to ThreadCheckpoint using service
                thread_checkpoint = thread_state_service.convert_snapshot_to_thread_state(
                    state_snapshot,
                    thread_id,
                    subgraphs=subgraphs or False,
                )

                return thread_checkpoint
        except HTTPException:
            raise
        except Exception as e:
            logger.exception(
                "Failed to retrieve state at checkpoint '%s' for thread '%s'",
                checkpoint_id,
                thread_id,
            )
            raise HTTPException(
                500,
                f"Failed to retrieve state at checkpoint '{checkpoint_id}': {str(e)}",
            ) from e

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error retrieving checkpoint '%s' for thread '%s'", checkpoint_id, thread_id)
        raise HTTPException(500, f"Error retrieving checkpoint '{checkpoint_id}': {str(e)}") from e


@router.post("/threads/{thread_id}/state/checkpoint", response_model=ThreadState, responses={**NOT_FOUND})
async def get_thread_state_at_checkpoint_post(
    thread_id: str,
    request: ThreadCheckpointPostRequest,
    user: User = Depends(get_current_user),
) -> ThreadState:
    """Get the thread state at a specific checkpoint (POST variant).

    Identical to the GET checkpoint endpoint but accepts the checkpoint
    configuration in the request body. Useful when the checkpoint namespace
    contains characters that are awkward in URL paths.
    """
    checkpoint = request.checkpoint
    if not checkpoint.checkpoint_id:
        raise HTTPException(400, "checkpoint_id is required in checkpoint configuration")

    subgraphs = request.subgraphs
    checkpoint_ns = checkpoint.checkpoint_ns if checkpoint.checkpoint_ns else None

    output = await get_thread_state_at_checkpoint(
        thread_id,
        checkpoint.checkpoint_id,
        subgraphs,
        checkpoint_ns,
        user,
    )
    return output


@router.post("/threads/{thread_id}/history", response_model=list[ThreadState], responses={**NOT_FOUND})
async def get_thread_history_post(
    thread_id: str,
    request: ThreadHistoryRequest,
    user: User = Depends(get_current_user),
) -> list[ThreadState]:
    """Get the checkpoint history for a thread (POST variant).

    Returns a list of past states ordered from newest to oldest. Use `limit`
    to control how many states are returned and `before` to paginate.
    """
    try:
        limit = request.limit or 10
        if not isinstance(limit, int) or limit < 1 or limit > 1000:
            raise HTTPException(422, "Invalid limit; must be an integer between 1 and 1000")

        before = request.before
        metadata = request.metadata
        checkpoint = request.checkpoint or {}
        subgraphs = bool(request.subgraphs) if request.subgraphs is not None else False
        checkpoint_ns = request.checkpoint_ns

        graph_id = await _get_thread_graph_id(thread_id, user)
        if not graph_id:
            logger.info(f"history POST: no graph_id set for thread {thread_id}")
            return []

        from aegra_api.services.langgraph_service import (
            create_thread_config,
            get_langgraph_service,
        )

        langgraph_service = get_langgraph_service()

        config: dict[str, Any] = create_thread_config(thread_id, user)
        if checkpoint:
            cfg_cp = checkpoint_coordinates(checkpoint)
            if checkpoint_ns is not None:
                cfg_cp.setdefault("checkpoint_ns", checkpoint_ns)
            config["configurable"].update(cfg_cp)
        elif checkpoint_ns is not None:
            config["configurable"]["checkpoint_ns"] = checkpoint_ns

        # Convert `before` to a RunnableConfig for aget_state_history.
        # The SDK sends `before` as either a checkpoint ID string, a raw
        # checkpoint dict, or a full RunnableConfig with a "configurable" key.
        # No thread_id scrub here: aget_state_history reads only checkpoint_id
        # from `before` (the thread comes from the main config, pinned above).
        before_config: dict[str, Any] | None = None
        if isinstance(before, str):
            before_config = {"configurable": {"checkpoint_id": before}}
        elif isinstance(before, dict):
            before_config = before if "configurable" in before else {"configurable": before}

        state_snapshots = []
        kwargs: dict[str, Any] = {
            "limit": limit,
            "before": before_config,
        }
        if metadata is not None:
            # LangGraph names the checkpoint-metadata filter `filter`.
            kwargs["filter"] = metadata

        async with langgraph_service.get_graph(
            graph_id,
            config=config,
            access_context="threads.read",
            user=user,
        ) as agent:
            # Some LangGraph versions support subgraphs flag; pass if available
            try:
                async for snapshot in agent.aget_state_history(config, subgraphs=subgraphs, **kwargs):
                    state_snapshots.append(snapshot)
            except TypeError:
                # Fallback if subgraphs not supported in this version
                async for snapshot in agent.aget_state_history(config, **kwargs):
                    state_snapshots.append(snapshot)

        # Convert outside the async with so the graph context is closed first
        thread_states = thread_state_service.convert_snapshots_to_thread_states(state_snapshots, thread_id)

        return thread_states

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in history POST for thread %s", thread_id)
        msg = str(e).lower()
        if "not found" in msg or "no checkpoint" in msg:
            return []
        raise HTTPException(500, f"Error retrieving thread history: {str(e)}") from e


@router.get("/threads/{thread_id}/history", response_model=list[ThreadState], responses={**NOT_FOUND})
async def get_thread_history_get(
    thread_id: str,
    limit: int = Query(10, ge=1, le=1000, description="Number of states to return"),
    before: str | None = Query(None, description="Return states before this checkpoint ID"),
    subgraphs: bool | None = Query(False, description="Include states from subgraphs"),
    checkpoint_ns: str | None = Query(None, description="Checkpoint namespace"),
    metadata: str | None = Query(None, description="JSON-encoded metadata filter"),
    user: User = Depends(get_current_user),
) -> list[ThreadState]:
    """Get the checkpoint history for a thread.

    Returns a list of past states ordered from newest to oldest. Use `limit`
    to control how many states are returned and `before` to paginate.
    """
    parsed_metadata: dict[str, Any] | None = None
    if metadata:
        try:
            parsed_metadata = json.loads(metadata)
            if not isinstance(parsed_metadata, dict):
                raise ValueError("metadata must be a JSON object")
        except Exception as e:
            raise HTTPException(422, f"Invalid metadata query param: {e}") from e
    req = ThreadHistoryRequest(
        limit=limit,
        before=before,
        metadata=parsed_metadata,
        checkpoint=None,
        subgraphs=subgraphs,
        checkpoint_ns=checkpoint_ns,
    )
    return await get_thread_history_post(thread_id, req, user)


@router.delete(
    "/threads/{thread_id}",
    responses={
        **NOT_FOUND,
        500: {
            "model": AgentProtocolError,
            "description": "Checkpoint cleanup failed; the thread is preserved and the delete can be retried",
        },
    },
)
async def delete_thread(
    thread_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> dict[str, str]:
    """Delete a thread by its ID.

    Permanently removes the thread, its metadata, and its checkpoint history
    stored in the graph backend. Any active runs on the thread are
    automatically cancelled before deletion.
    """
    # Authorization check
    ctx = build_auth_context(user, "threads", "delete")
    value = {"thread_id": thread_id}
    filters = await handle_event(ctx, value)

    stmt = select(ThreadORM).where(ThreadORM.thread_id == thread_id, ThreadORM.user_id == user.identity)
    # Deleting by id must respect the handler filter too, or a scoped handler
    # blocks listing a thread while still allowing its deletion.
    auth_filter = build_metadata_filter(ThreadORM.metadata_json, filters)
    if auth_filter is not None:
        stmt = stmt.where(auth_filter)
    thread = await session.scalar(stmt)
    if not thread:
        raise HTTPException(404, f"Thread '{thread_id}' not found")

    active_runs_stmt = select(RunORM).where(
        RunORM.thread_id == thread_id,
        RunORM.user_id == user.identity,
        RunORM.status.in_(["pending", "running"]),
    )
    active_runs_list = (await session.scalars(active_runs_stmt)).all()

    if active_runs_list:
        logger.info(f"Cancelling {len(active_runs_list)} active runs for thread {thread_id}")
        for run in active_runs_list:
            run_id = run.run_id
            await interrupt_run_before_delete(run)
            await streaming_service.cancel_run(run_id)
            task = active_runs.pop(run_id, None)
            if task and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    # Checkpoints first: if this fails the thread row survives and the client
    # can retry; the reverse order would orphan LangGraph checkpoint rows.
    await db_manager.get_checkpointer().adelete_thread(thread_id)

    await session.delete(thread)
    await session.commit()

    return {"status": "deleted"}


@router.post("/threads/prune", response_model=ThreadPruneResponse)
async def prune_threads(
    request: ThreadPruneRequest | None = Body(None),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> ThreadPruneResponse:
    """Prune threads by ID, or apply TTL policies to the caller's expired threads.

    With a body, each listed thread is deleted (strategy `delete`) or has its
    checkpoint history compacted (strategy `keep_latest`). Without a body,
    threads whose TTL has expired get their own TTL strategy. Threads with
    active runs are skipped either way.
    """
    # Authorization check — pruning is a bulk threads.delete
    ctx = build_auth_context(user, "threads", "delete")
    filters = await handle_event(ctx, {"thread_ids": request.thread_ids} if request else {})
    auth_filter = build_metadata_filter(ThreadORM.metadata_json, filters)

    if request is None:
        deleted, pruned = await prune_expired_threads_for_user(session, user_id=user.identity, auth_filter=auth_filter)
        return ThreadPruneResponse(pruned_count=deleted + pruned, deleted=deleted, pruned=pruned)

    count = await prune_threads_by_id(
        session,
        thread_ids=request.thread_ids,
        strategy=request.strategy,
        user_id=user.identity,
        auth_filter=auth_filter,
    )
    if request.strategy == "delete":
        return ThreadPruneResponse(pruned_count=count, deleted=count)
    return ThreadPruneResponse(pruned_count=count, pruned=count)


# exclude_unset: a search without extract must not grow an `extracted: null` key.
@router.post("/threads/search", response_model=list[ThreadSearchItem], response_model_exclude_unset=True)
async def search_threads(
    request: ThreadSearchRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[Thread] | JSONResponse:
    """Search threads with filters.

    Filter by IDs, status, metadata or state values. Results are paginated via
    `limit` and `offset` and ordered by creation time (newest first). Use
    `select` to return only some fields and `extract` to read single paths
    out of each thread's values, metadata or interrupts.
    """
    # Authorization check
    ctx = build_auth_context(user, "threads", "search")
    # select and extract shape the response, they filter nothing.
    value = request.model_dump(exclude={"select", "extract"})
    filters = await handle_event(ctx, value)

    stmt = select(ThreadORM).where(ThreadORM.user_id == user.identity)
    # Compile the handler filter rather than merging only its "metadata" key:
    # the flat shape and the $eq/$contains/$or/$and operators were dropped here.
    auth_filter = build_metadata_filter(ThreadORM.metadata_json, filters)
    if auth_filter is not None:
        stmt = stmt.where(auth_filter)

    if request.status:
        stmt = stmt.where(ThreadORM.status == request.status)

    if request.metadata:
        # JSONB containment: type-correct, deep-nested, GIN-indexable. Mirrors
        # AssistantService.search_assistants for cross-endpoint consistency.
        stmt = stmt.where(ThreadORM.metadata_json.op("@>")(request.metadata))

    if request.values:
        stmt = stmt.where(ThreadORM.values_json.op("@>")(request.values))

    if request.ids is not None:
        stmt = stmt.where(ThreadORM.thread_id.in_(request.ids))

    offset = request.offset or 0
    limit = request.limit if request.limit is not None else effective_search_limit()
    column, asc = _resolve_sort(request)
    direction = column.asc() if asc else column.desc()
    # Secondary sort on thread_id keeps offset pagination stable when the
    # primary sort key has duplicates (status buckets, microsecond ties).
    stmt = stmt.order_by(direction, ThreadORM.thread_id.asc()).offset(offset).limit(limit)

    if request.select is None and request.extract is None:
        result = await session.scalars(stmt)
        return [_serialize_thread(t) for t in result.all()]

    # Parsed once here: the projection resolves every path on every row.
    extract_paths = (
        {alias: parse_extract_path(path) for alias, path in request.extract.items()}
        if request.extract is not None
        else None
    )
    state_fields = _state_fields_needed(request, extract_paths)
    # Unread state columns stay out of the query: a thread's values can hold its whole conversation.
    stmt = stmt.options(
        *(defer(col, raiseload=True) for name, col in _STATE_COLUMNS.items() if name not in state_fields)
    )
    result = await session.scalars(stmt)
    items = [_project_thread(t, request, state_fields, extract_paths) for t in result.all()]
    # sqlalchemy_safe would drop user keys starting with `_sa` from values, metadata and extracted.
    return JSONResponse(jsonable_encoder(items, sqlalchemy_safe=False))
