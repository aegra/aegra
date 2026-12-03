"""Run endpoints for Agent Protocol"""

import asyncio
from collections.abc import AsyncGenerator, MutableMapping
from typing import Annotated, Any

import anyio
import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, StreamingResponse
from redis import RedisError
from sqlalchemy import ColumnElement, delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only
from sse_starlette import EventSourceResponse

from aegra_api.core.active_runs import active_runs, executing_runs
from aegra_api.core.auth_deps import auth_dependency, get_current_user
from aegra_api.core.auth_handlers import build_auth_context, handle_event
from aegra_api.core.auth_scope import ensure_thread_visible
from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.core.orm import _get_session_maker, get_session
from aegra_api.core.sse import create_end_event, get_sse_headers, make_sse_response, sse_to_bytes
from aegra_api.models import Run, RunCreate, RunsCancel, RunStatus, User
from aegra_api.models.enums import RunCancellationAction
from aegra_api.models.errors import CONFLICT, NOT_FOUND, SSE_RESPONSE
from aegra_api.models.runs import RunListItem, RunSelectField
from aegra_api.services.broker import broker_manager
from aegra_api.services.run_preparation import _apply_create_run_auth, _prepare_run
from aegra_api.services.run_status import (
    ACTIVE_RUN_STATES,
    QUEUED_RUN_STATE,
    cancel_queued_run,
    cancel_queued_run_by_id,
    dispatch_next_queued_run,
    interrupt_unowned_run,
)
from aegra_api.services.run_waiters import TERMINAL_STATES, encode_output, heartbeat_wait_body, run_result_body
from aegra_api.services.streaming_service import streaming_service
from aegra_api.services.webhook_delivery import job_for_run
from aegra_api.settings import settings
from aegra_api.utils.status_compat import validate_run_status

router = APIRouter(tags=["Thread Runs"], dependencies=auth_dependency)

logger = structlog.getLogger(__name__)


# active_runs is imported from aegra_api.core.active_runs (dependency-free module)

# Default stream modes for background run execution
DEFAULT_STREAM_MODES = ["values"]

# cancel?wait=1 and force-delete poll for the run to reach a terminal state: 20 x 0.5s.
_SETTLE_ATTEMPTS = 20
_SETTLE_INTERVAL_SECONDS = 0.5


async def _reread_run(session: AsyncSession, run_id: str, thread_id: str, user_id: str) -> RunORM | None:
    """Re-query rather than ``refresh()``: a row deleted meanwhile must read as None, not 500."""
    session.expire_all()  # sync method, clears cache
    return await session.scalar(
        select(RunORM).where(
            RunORM.run_id == str(run_id),
            RunORM.thread_id == thread_id,
            RunORM.user_id == user_id,
        )
    )


async def _reload_run(session: AsyncSession, run_orm: RunORM) -> RunORM | None:
    """Re-read one row in place, None when it was deleted meanwhile. No ``expire_all``: a bulk
    cancel is still iterating this row's siblings, and ``refresh()`` would 500 on a vanished row."""
    return await session.scalar(
        select(RunORM)
        .where(
            RunORM.run_id == run_orm.run_id,
            RunORM.thread_id == run_orm.thread_id,
            RunORM.user_id == run_orm.user_id,
        )
        .execution_options(populate_existing=True)
    )


def _run_status_filter(status: str | None) -> list[ColumnElement[bool]]:
    """``pending`` covers the internal ``queued`` state it is reported as; ``queued`` itself is not public."""
    if status is None:
        return []
    if status == QUEUED_RUN_STATE:
        raise HTTPException(status_code=422, detail="Unknown run status 'queued'; parked runs are listed as 'pending'")
    if status == "pending":
        return [RunORM.status.in_(("pending", QUEUED_RUN_STATE))]
    return [RunORM.status == status]


# A selected field the row derives instead of storing: the column it is read from.
_SELECT_SOURCE_COLUMNS = {"multitask_strategy": "execution_params"}


def _selected_value(row: RunORM, name: str) -> Any:
    """A ``select`` field as the Run model reports it: a parked run is ``pending`` on the wire."""
    value = getattr(row, name)
    return "pending" if name == "status" and value == QUEUED_RUN_STATE else value


async def _wait_for_run_to_settle(session: AsyncSession, run_id: str, thread_id: str, user_id: str) -> bool:
    """Poll until the run is terminal or its row is gone. False when the window expired."""
    for _ in range(_SETTLE_ATTEMPTS):
        await asyncio.sleep(_SETTLE_INTERVAL_SECONDS)
        fresh = await _reread_run(session, run_id, thread_id, user_id)
        if fresh is None or fresh.status in TERMINAL_STATES:
            return True
    return False


async def _request_run_interruption(
    session: AsyncSession,
    run_orm: RunORM,
    action: RunCancellationAction,
) -> None:
    """Interrupt a run without overwriting a terminal or live-owned one: a parked (``queued``) run
    is dropped in place, and one promoted since the caller's read is cancelled as the active run."""
    if run_orm.status in TERMINAL_STATES:
        return

    if run_orm.status == QUEUED_RUN_STATE:
        if await cancel_queued_run(session, run_orm.run_id, run_orm.thread_id, user_id=run_orm.user_id):
            # Nothing executes a queued run, but a client may be streaming it: close
            # that stream. Best-effort — the cancellation itself is already committed.
            try:
                await streaming_service.signal_run_cancelled(run_orm.run_id)
            except (RedisError, OSError):
                logger.exception("Failed to signal queued run cancellation", run_id=run_orm.run_id)
            return
        # Promoted meanwhile: fall through and cancel it like any active run.
        promoted = await _reload_run(session, run_orm)
        if promoted is None or promoted.status in TERMINAL_STATES:
            return
        run_orm = promoted

    if run_orm.run_id in executing_runs:
        # Its graph executes in this process: the task writes ``interrupted`` (and sends the webhook)
        # once it has stopped, which keeps the thread occupied until then. Only ask it to stop here.
        if action == "interrupt":
            await streaming_service.interrupt_run(run_orm.run_id)
        else:
            await streaming_service.cancel_run(run_orm.run_id)
        return

    claimed_by = run_orm.claimed_by
    reconciled = await interrupt_unowned_run(
        session,
        run_orm.run_id,
        run_orm.thread_id,
        user_id=run_orm.user_id,
        webhook_job=job_for_run(run_orm),
    )

    if reconciled:
        # A delayed worker can outlive an expired lease, so request a stop.
        # Signaling stays here to close streams when no executor owns the run.
        if action == "interrupt":
            await streaming_service.interrupt_run(run_orm.run_id, emit_end_event=False)
        else:
            await streaming_service.cancel_run(run_orm.run_id, emit_end_event=False)
        try:
            await streaming_service.signal_run_cancelled(run_orm.run_id)
        except (RedisError, OSError):
            # Database reconciliation has already committed. A broker outage
            # must not turn the successful interruption into an API error.
            logger.exception("Failed to signal reconciled run interruption", run_id=run_orm.run_id)
        # A run never claimed by a worker has no task left anywhere. A claimed one whose lease
        # merely expired may still be executing; its exit is what promotes the queue.
        if claimed_by is None:
            await dispatch_next_queued_run(run_orm.thread_id)
        return

    current = await _reload_run(session, run_orm)
    if current is None or current.status in TERMINAL_STATES:
        return

    if action == "interrupt":
        await streaming_service.interrupt_run(run_orm.run_id)
    else:
        await streaming_service.cancel_run(run_orm.run_id)


@router.post("/threads/{thread_id}/runs", response_model=Run, responses={**NOT_FOUND, **CONFLICT})
async def create_run(
    thread_id: str,
    request: RunCreate,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Run:
    """Create and execute a new run.

    Starts graph execution asynchronously and returns the run record
    immediately with status `pending`. Poll the run or use the stream
    endpoint to follow progress. Provide either `input` or `command` (for
    human-in-the-loop resumption) but not both.
    """
    existing_thread = await session.scalar(select(ThreadORM).where(ThreadORM.thread_id == thread_id))
    if existing_thread and existing_thread.user_id != user.identity:
        raise HTTPException(404, f"Thread '{thread_id}' not found")

    await _apply_create_run_auth(user, thread_id, request, session=session, thread_exists=existing_thread is not None)

    _run_id, run, _job = await _prepare_run(session, thread_id, request, user, initial_status="pending")

    return run


@router.post("/threads/{thread_id}/runs/stream", responses={**SSE_RESPONSE, **NOT_FOUND, **CONFLICT})
async def create_and_stream_run(
    thread_id: str,
    request: RunCreate,
    user: User = Depends(get_current_user),
) -> EventSourceResponse:
    """Create a new run and stream its execution via SSE.

    Returns a `text/event-stream` response with Server-Sent Events. Each
    event has a `type` field (e.g. `values`, `updates`, `messages`,
    `metadata`, `end`) and a JSON `data` payload.

    Set `on_disconnect` to `"continue"` if the run should keep executing
    after the client disconnects (default is `"cancel"`). Use `stream_mode`
    to control which event types are emitted.

    A periodic SSE keepalive comment is sent every
    ``KEEPALIVE_INTERVAL_SECS`` so idle proxies don't drop long-running
    silent nodes (e.g. agents holding an upstream WebSocket).
    """
    maker = _get_session_maker()
    async with maker() as session:
        existing_thread = await session.scalar(select(ThreadORM).where(ThreadORM.thread_id == thread_id))
        if existing_thread and existing_thread.user_id != user.identity:
            raise HTTPException(404, f"Thread '{thread_id}' not found")

        await _apply_create_run_auth(
            user, thread_id, request, session=session, thread_exists=existing_thread is not None
        )

        run_id, run, _job = await _prepare_run(session, thread_id, request, user, initial_status="pending")

    # Default to cancel on disconnect - this matches user expectation that clicking
    # "Cancel" in the frontend will stop the backend task. Users can explicitly
    # set on_disconnect="continue" if they want the task to continue.
    cancel_on_disconnect = (request.on_disconnect or "cancel").lower() == "cancel"

    async def _cancel_on_client_close(_msg: MutableMapping[str, Any]) -> None:
        # A parked (queued) run has no task for the broker to cancel, so drop it in the database;
        # kept separate from the broker step so a failure in one cannot skip the other.
        try:
            # sse-starlette's anyio cancel punches through asyncio.shield (#530): shield the
            # checkout so a disconnect mid-query cannot leak the pooled connection.
            with anyio.CancelScope(shield=True):
                dropped = await cancel_queued_run_by_id(run_id, thread_id, user_id=user.identity)
        except SQLAlchemyError:
            dropped = False
            logger.exception("Failed to drop queued run on client disconnect", run_id=run_id)
        if dropped:
            # Nothing will ever execute the run, so nobody else ends the stream another
            # client may still hold on it.
            try:
                with anyio.CancelScope(shield=True):
                    await streaming_service.signal_run_cancelled(run_id)
            except (RedisError, OSError):
                logger.exception("Failed to close a dropped run's stream on client disconnect", run_id=run_id)
            return
        try:
            await broker_manager.request_cancel(run_id, "cancel")
        except (RedisError, OSError):
            # Swallow infra/transport failures so sse-starlette's task group
            # tears down cleanly. Programmer errors (TypeError, AttributeError,
            # ...) propagate. The lease reaper picks up unreachable runs.
            # OSError covers ConnectionError/TimeoutError (3.11+ subclasses).
            logger.exception("Failed to cancel run on client disconnect", run_id=run_id)

    close_handler = _cancel_on_client_close if cancel_on_disconnect else None

    return make_sse_response(
        sse_to_bytes(streaming_service.stream_run_execution(run, None)),
        close_handler=close_handler,
        headers={
            **get_sse_headers(),
            "Location": f"/threads/{thread_id}/runs/{run_id}/stream",
            "Content-Location": f"/threads/{thread_id}/runs/{run_id}",
        },
    )


@router.get("/threads/{thread_id}/runs/{run_id}", response_model=Run, responses={**NOT_FOUND})
async def get_run(
    thread_id: str,
    run_id: str,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Run:
    """Get a run by its ID.

    Returns the current state of the run including its status, input, output,
    and error information.
    """
    # Reading a run authorizes as a thread read (Agent Protocol has no `runs`
    # resource); @auth.on.threads.read covers it.
    ctx = build_auth_context(user, "threads", "read")
    value = {"run_id": run_id, "thread_id": thread_id}
    await ensure_thread_visible(thread_id, user, await handle_event(ctx, value), session=session)

    stmt = select(RunORM).where(
        RunORM.run_id == str(run_id),
        RunORM.thread_id == thread_id,
        RunORM.user_id == user.identity,
    )
    logger.info(f"[get_run] querying DB run_id={run_id} thread_id={thread_id} user={user.identity}")
    run_orm = await session.scalar(stmt)
    if not run_orm:
        raise HTTPException(404, f"Run '{run_id}' not found")

    # Refresh to ensure we have the latest data (in case background task updated it)
    await session.refresh(run_orm)

    logger.info(
        f"[get_run] found run status={run_orm.status} user={user.identity} thread_id={thread_id} run_id={run_id}"
    )
    # Convert to Pydantic
    return Run.model_validate(run_orm)


@router.get("/threads/{thread_id}/runs", response_model=list[RunListItem])
async def list_runs(
    thread_id: str,
    limit: int = Query(10, ge=1, description="Maximum number of runs to return"),
    offset: int = Query(0, ge=0, description="Number of runs to skip for pagination"),
    status: str | None = Query(
        None,
        description="Filter by run status (pending, running, success, error, timeout, interrupted). "
        "`pending` includes runs queued behind another run on the thread.",
    ),
    fields: Annotated[
        list[RunSelectField] | None,
        Query(
            alias="select",
            description="Run fields to return. Omit to return every field. "
            "Leave out `output` to skip loading each run's final state.",
        ),
    ] = None,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[Run] | JSONResponse:
    """List runs for a thread.

    Returns runs ordered by creation time (newest first). Use `status` to
    filter, `limit`/`offset` to paginate and `select` to return only some fields.
    """
    stmt = (
        select(RunORM)
        .where(
            RunORM.thread_id == thread_id,
            RunORM.user_id == user.identity,
            *_run_status_filter(status),
        )
        .limit(limit)
        .offset(offset)
        .order_by(RunORM.created_at.desc())
    )
    names = list(dict.fromkeys(fields)) if fields else None
    if names:
        # Unselected columns stay out of the query: one run's output can be the whole thread history.
        stmt = stmt.options(load_only(*(getattr(RunORM, _SELECT_SOURCE_COLUMNS.get(name, name)) for name in names)))
    logger.info(f"[list_runs] querying DB thread_id={thread_id} user={user.identity}")
    result = await session.scalars(stmt)
    rows = result.all()
    logger.info(f"[list_runs] total={len(rows)} user={user.identity} thread_id={thread_id}")
    if names:
        return JSONResponse(jsonable_encoder([{name: _selected_value(row, name) for name in names} for row in rows]))
    return [Run.model_validate(r) for r in rows]


@router.patch("/threads/{thread_id}/runs/{run_id}", response_model=Run, responses={**NOT_FOUND})
async def update_run(
    thread_id: str,
    run_id: str,
    request: RunStatus,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Run:
    """Update a run's status.

    Primarily used to interrupt a running execution. Set `status` to
    `"interrupted"` to cooperatively stop the run. When a live worker owns
    the run, interruption is asynchronous and the response may still report
    `pending` or `running`. Poll or stream the run until it becomes terminal.
    """
    logger.info(f"[update_run] fetch for update run_id={run_id} thread_id={thread_id} user={user.identity}")
    run_orm = await session.scalar(
        select(RunORM).where(
            RunORM.run_id == str(run_id),
            RunORM.thread_id == thread_id,
            RunORM.user_id == user.identity,
        )
    )
    if not run_orm:
        raise HTTPException(404, f"Run '{run_id}' not found")

    # Handle interruption/cancellation
    # Validate status conforms to API specification
    validated_status = validate_run_status(request.status)

    if validated_status == "interrupted":
        logger.info(f"[update_run] cancelling/interrupting run_id={run_id} user={user.identity} thread_id={thread_id}")
        await _request_run_interruption(session, run_orm, "interrupt")

    # Return final run state
    await session.refresh(run_orm)
    return Run.model_validate(run_orm)


@router.get("/threads/{thread_id}/runs/{run_id}/join", responses={**NOT_FOUND})
async def join_run(
    thread_id: str,
    run_id: str,
    user: User = Depends(get_current_user),
) -> StreamingResponse:
    """Wait for a run to complete and return its output.

    Returns a chunked ``application/json`` response. While the run is still
    executing, the server sends periodic ``\\n`` heartbeat bytes to keep the
    connection alive through proxies and load balancers (AWS ALB, Cloudflare,
    etc.). The final chunk is the JSON result. Leading whitespace is ignored
    by JSON parsers, so clients can parse the concatenated body normally.

    If the run is already in a terminal state, the output is returned
    immediately with no heartbeat overhead.

    A run that failed, or that the wait gave up on, returns
    ``{"__error__": {"error": ..., "message": ...}}`` instead of an output.
    ``langgraph_sdk``'s ``runs.join`` hands that body back as-is, unlike
    ``runs.wait``, which inspects the key and raises.

    Sessions are managed manually (not via ``Depends``) to avoid holding a
    pool connection during the long wait.
    """
    maker = _get_session_maker()

    # Short-lived session: validate run exists and check terminal state
    async with maker() as session:
        run_orm = await session.scalar(
            select(RunORM).where(
                RunORM.run_id == str(run_id),
                RunORM.thread_id == thread_id,
                RunORM.user_id == user.identity,
            )
        )
        if not run_orm:
            raise HTTPException(404, f"Run '{run_id}' not found")

        if run_orm.status in TERMINAL_STATES:
            return StreamingResponse(
                iter([encode_output(run_result_body(run_orm, str(run_id)))]),
                media_type="application/json",
            )

    return StreamingResponse(
        heartbeat_wait_body(
            run_id,
            thread_id,
            user.identity,
            timeout=settings.worker.BG_JOB_TIMEOUT_SECS,
        ),
        media_type="application/json",
        headers={
            "Location": f"/threads/{thread_id}/runs/{run_id}/join",
            "Content-Location": f"/threads/{thread_id}/runs/{run_id}",
        },
    )


@router.post("/threads/{thread_id}/runs/wait", responses={**NOT_FOUND, **CONFLICT})
async def wait_for_run(
    thread_id: str,
    request: RunCreate,
    user: User = Depends(get_current_user),
) -> StreamingResponse:
    """Create a run, execute it, and wait for completion.

    Returns a chunked ``application/json`` response with periodic ``\\n``
    heartbeat bytes to keep the connection alive. The final chunk is the
    JSON result. Uses ``BG_JOB_TIMEOUT_SECS`` (default 1 hour) as the
    safety-net timeout.

    A run that failed, or that the wait gave up on, returns
    ``{"__error__": {"error": ..., "message": ...}}`` instead of an output;
    the LangGraph SDK reads that key and raises.

    Sessions are managed manually (not via ``Depends``) to avoid holding a
    pool connection during the long wait.
    """
    maker = _get_session_maker()

    # Session block: all pre-execution DB work (validate, create run, submit)
    async with maker() as session:
        existing_thread = await session.scalar(select(ThreadORM).where(ThreadORM.thread_id == thread_id))
        if existing_thread and existing_thread.user_id != user.identity:
            raise HTTPException(404, f"Thread '{thread_id}' not found")

        await _apply_create_run_auth(
            user, thread_id, request, session=session, thread_exists=existing_thread is not None
        )

        run_id, _run, _job = await _prepare_run(session, thread_id, request, user, initial_status="pending")

    # No pool connection held from here — safe for long waits
    return StreamingResponse(
        heartbeat_wait_body(
            run_id,
            thread_id,
            user.identity,
            timeout=settings.worker.BG_JOB_TIMEOUT_SECS,
        ),
        media_type="application/json",
        headers={
            "Location": f"/threads/{thread_id}/runs/{run_id}/join",
            "Content-Location": f"/threads/{thread_id}/runs/{run_id}",
        },
    )


@router.get("/threads/{thread_id}/runs/{run_id}/stream", responses={**SSE_RESPONSE, **NOT_FOUND})
async def stream_run(
    thread_id: str,
    run_id: str,
    last_event_id: str | None = Header(None, alias="Last-Event-ID"),
    _stream_mode: str | None = Query(None, description="Override the stream mode for this connection."),
    user: User = Depends(get_current_user),
) -> EventSourceResponse:
    """Stream an existing run's execution via SSE.

    Attach to a run that was created without streaming (e.g. via the create
    endpoint) to receive its events in real time. If the run has already
    finished, a single `end` event is emitted. Use the `Last-Event-ID`
    header to resume from a specific event after a disconnect.

    A periodic SSE keepalive comment is sent every
    ``KEEPALIVE_INTERVAL_SECS`` so idle proxies don't drop attached streams.
    """
    maker = _get_session_maker()
    async with maker() as session:
        logger.info(f"[stream_run] fetch for stream run_id={run_id} thread_id={thread_id} user={user.identity}")
        run_orm = await session.scalar(
            select(RunORM).where(
                RunORM.run_id == str(run_id),
                RunORM.thread_id == thread_id,
                RunORM.user_id == user.identity,
            )
        )
        if not run_orm:
            raise HTTPException(404, f"Run '{run_id}' not found")

        logger.info(f"[stream_run] status={run_orm.status} user={user.identity} thread_id={thread_id} run_id={run_id}")
        run_status = run_orm.status
        run_model = Run.model_validate(run_orm)
    # No client_close_handler_callable: this is a reconnect-style endpoint, so
    # a single client disconnecting must not cancel the shared run — other
    # consumers may still be attached via /join or another /stream.
    # If already terminal and no Last-Event-ID, just emit end.
    # If Last-Event-ID is present, fall through to stream_run_execution
    # which will replay missed events from the buffer before ending.
    if run_status in TERMINAL_STATES and not last_event_id:
        final_status = "error" if run_status == "error" else run_status

        async def generate_final() -> AsyncGenerator[str, None]:
            yield create_end_event(status=final_status)

        logger.info(f"[stream_run] starting terminal stream run_id={run_id} status={run_status}")
        return make_sse_response(
            sse_to_bytes(generate_final()),
            headers={
                **get_sse_headers(),
                "Location": f"/threads/{thread_id}/runs/{run_id}/stream",
                "Content-Location": f"/threads/{thread_id}/runs/{run_id}",
            },
        )

    # Stream active or pending runs via broker

    return make_sse_response(
        sse_to_bytes(streaming_service.stream_run_execution(run_model, last_event_id)),
        headers={
            **get_sse_headers(),
            "Location": f"/threads/{thread_id}/runs/{run_id}/stream",
            "Content-Location": f"/threads/{thread_id}/runs/{run_id}",
        },
    )


@router.post(
    "/threads/{thread_id}/runs/{run_id}/cancel",
    response_model=Run,
    responses={**NOT_FOUND},
)
async def cancel_run_endpoint(
    thread_id: str,
    run_id: str,
    wait: int = Query(
        0,
        ge=0,
        le=1,
        description="Set to 1 to wait up to 10 seconds for the run task to settle before returning.",
    ),
    action: RunCancellationAction = Query(
        "cancel",
        description=(
            "Accepted for compatibility: 'cancel' and 'interrupt' both stop the run immediately "
            "and finalize it as interrupted."
        ),
    ),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Run:
    """Cancel a running execution.

    `action=cancel` and `action=interrupt` are currently aliases: both stop
    the run immediately and finalize it as interrupted. Neither action
    provides cooperative graph-level handling or guarantees saved partial
    state. Set `wait=1` to wait up to 10 seconds
    for the background task to settle before returning the updated run. The
    response may still report `pending` or `running` if the timeout expires.
    Without `wait=1`, a live-owned run is cancelled asynchronously, so the
    response may still report `pending` or `running`.
    """
    logger.info(f"[cancel_run] fetch run run_id={run_id} thread_id={thread_id} user={user.identity}")
    run_orm = await session.scalar(
        select(RunORM).where(
            RunORM.run_id == run_id,
            RunORM.thread_id == thread_id,
            RunORM.user_id == user.identity,
        )
    )
    if not run_orm:
        raise HTTPException(404, f"Run '{run_id}' not found")

    logger.info(f"[cancel_run] request {action} run_id={run_id} user={user.identity} thread_id={thread_id}")
    await _request_run_interruption(session, run_orm, action)

    # Optionally wait for the run to settle (bounded, ~10s)
    if wait:
        await _wait_for_run_to_settle(session, run_id, thread_id, user.identity)

    fresh = await _reread_run(session, run_id, thread_id, user.identity)
    if fresh is None:
        # Deleted while the cancel was in flight: the cancellation landed, the run is gone.
        raise HTTPException(404, f"Run '{run_id}' not found")
    return Run.model_validate(fresh)


@router.post("/runs/cancel", status_code=204, responses={**NOT_FOUND})
async def cancel_runs(
    request: RunsCancel,
    action: RunCancellationAction = Query(
        "interrupt",
        description=(
            "Accepted for compatibility: 'cancel' and 'interrupt' both stop the run immediately "
            "and finalize it as interrupted."
        ),
    ),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> None:
    """Cancel several runs at once, by status or by thread_id plus run_ids.

    Runs the caller does not own or that already finished are skipped. The
    thread must exist for the run_ids form; unknown run ids are ignored.
    """
    stmt = select(RunORM).where(RunORM.user_id == user.identity)
    if request.status is not None:
        # Runs parked behind another (internal queued) are reported as pending, so a
        # client cancelling its pending runs expects them included.
        active = ["pending", QUEUED_RUN_STATE, "running"] if request.status == "all" else [request.status]
        if request.status == "pending":
            active.append(QUEUED_RUN_STATE)
        stmt = stmt.where(RunORM.status.in_(active))
    else:
        thread_exists = await session.scalar(
            select(ThreadORM.thread_id).where(
                ThreadORM.thread_id == request.thread_id, ThreadORM.user_id == user.identity
            )
        )
        if not thread_exists:
            raise HTTPException(404, f"Thread '{request.thread_id}' not found")
        stmt = stmt.where(RunORM.thread_id == request.thread_id, RunORM.run_id.in_(request.run_ids or []))

    runs = (await session.scalars(stmt)).all()
    logger.info(
        "[cancel_runs] bulk cancel",
        action=action,
        user=user.identity,
        selector=request.model_dump(exclude_none=True),
        count=len(runs),
    )
    for run_orm in runs:
        await _request_run_interruption(session, run_orm, action)


@router.delete(
    "/threads/{thread_id}/runs/{run_id}",
    status_code=204,
    responses={**NOT_FOUND, **CONFLICT},
)
async def delete_run(
    thread_id: str,
    run_id: str,
    force: int = Query(0, ge=0, le=1, description="Set to 1 to cancel an active run before deleting it."),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> None:
    """Delete a run record.

    If the run is active (pending, running or enqueued) and `force=0`, returns 409
    Conflict. Set `force=1` to cancel the run first and then delete it; a run that has
    not stopped within the bounded wait (~10 s of polling, after up to ~10 s on an
    in-process task) is left in place with 409 for a retry.
    Returns 204 No Content on success.
    """
    # Deleting a run authorizes as a thread delete (Agent Protocol has no `runs`
    # resource); @auth.on.threads.delete covers it.
    ctx = build_auth_context(user, "threads", "delete")
    value = {"run_id": run_id, "thread_id": thread_id}
    await ensure_thread_visible(thread_id, user, await handle_event(ctx, value), session=session)
    logger.info(f"[delete_run] fetch run run_id={run_id} thread_id={thread_id} user={user.identity}")
    run_orm = await session.scalar(
        select(RunORM).where(
            RunORM.run_id == str(run_id),
            RunORM.thread_id == thread_id,
            RunORM.user_id == user.identity,
        )
    )
    if not run_orm:
        raise HTTPException(404, f"Run '{run_id}' not found")

    # If active and not forcing, reject deletion
    if run_orm.status in (*ACTIVE_RUN_STATES, QUEUED_RUN_STATE) and not force:
        raise HTTPException(
            status_code=409,
            detail="Run is active. Retry with force=1 to cancel and delete.",
        )

    # Force: cancel first. A queued run is dropped in place, a live one is asked to stop
    # (see _request_run_interruption).
    was_active = run_orm.status in (*ACTIVE_RUN_STATES, QUEUED_RUN_STATE)
    was_claimed = run_orm.claimed_by is not None
    if force and was_active:
        logger.info(f"[delete_run] force-cancelling active run run_id={run_id}")
        # The row is deleted only once the run is terminal, so whoever ended it has already sent
        # its webhook; a worker never finds the row of a run it is still executing gone.
        await _request_run_interruption(session, run_orm, "cancel")
        # Best-effort: wait for the local task to settle, bounded like the row poll below so a task
        # that ignores its cancel cannot hold the request forever.
        task = active_runs.get(run_id)
        if task:
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=_SETTLE_ATTEMPTS * _SETTLE_INTERVAL_SECONDS)
            except TimeoutError:
                logger.info(f"[delete_run] run task still executing after the bounded wait run_id={run_id}")
            except (asyncio.CancelledError, Exception) as exc:
                logger.debug(f"[delete_run] run task ended with {type(exc).__name__}; the row decides run_id={run_id}")
        fresh = await _reread_run(session, run_id, thread_id, user.identity)
        # A row deleted meanwhile needs no wait: the DELETE below matches nothing and 204
        # stays the honest answer for "this run is gone".
        if (
            fresh is not None
            and fresh.status in ACTIVE_RUN_STATES
            and not await _wait_for_run_to_settle(session, run_id, thread_id, user.identity)
        ):
            # Still executing on a worker after the bounded wait: never delete a row a live worker
            # owns or promote behind it while it may still write checkpoints. The client retries.
            raise HTTPException(
                status_code=409,
                detail="Run is still executing; cancellation was requested but has not completed. "
                "Retry the delete once the run has stopped.",
            )
        # Terminal now (or never had a task): its own finalize / the reconciliation above has
        # already reset the thread, so nothing is left to converge here but the row itself.

    # Delete the record
    await session.execute(
        delete(RunORM).where(
            RunORM.run_id == str(run_id),
            RunORM.thread_id == thread_id,
            RunORM.user_id == user.identity,
        )
    )
    await session.commit()

    # Clean up active task if exists
    task = active_runs.pop(run_id, None)
    if task and not task.done():
        task.cancel()

    if was_active and not was_claimed:
        # Whatever was parked behind the deleted run may start now. Behind a run a worker had
        # claimed, that worker's exit or the reaper promotes it (see _request_run_interruption).
        await dispatch_next_queued_run(thread_id)

    # 204 No Content
    return
