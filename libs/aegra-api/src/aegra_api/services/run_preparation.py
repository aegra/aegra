"""Run preparation logic extracted from api/runs.py.

Contains the shared run-creation helper, thread metadata updates,
resume-command validation, and config/context merging logic.
"""

import asyncio
from datetime import UTC, datetime
from functools import cache
from typing import Any, NamedTuple, cast
from uuid import uuid4

import structlog
from asgi_correlation_id import correlation_id
from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError
from redis import RedisError
from sqlalchemy import ColumnElement, CursorResult, case, func, literal_column, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from aegra_api.config import load_checkpointer_config
from aegra_api.constants import SYSTEM_USER_ID
from aegra_api.core.auth_filters import build_metadata_filter
from aegra_api.core.auth_handlers import build_auth_context, handle_event
from aegra_api.core.auth_scope import ensure_thread_visible, scalar_in_session
from aegra_api.core.orm import Assistant as AssistantORM
from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.core.orm import _get_session_maker
from aegra_api.models import Run, RunCreate, User
from aegra_api.models.enums import MULTITASK_DEFAULT
from aegra_api.models.errors import DetailedHTTPException
from aegra_api.models.run_job import RunBehavior, RunExecution, RunIdentity, RunJob
from aegra_api.models.runs import Durability
from aegra_api.services.executor import executor
from aegra_api.services.graph_factory import ContextValidationError, restrict_to_declared_context, validate_context
from aegra_api.services.langgraph_service import get_langgraph_service
from aegra_api.services.run_status import (
    ACTIVE_RUN_STATES,
    OPEN_RUN_STATES,
    QUEUED_RUN_STATE,
    RUNS_ON_PAUSE_KEY,
    EndedRun,
    ended_run_of,
    mark_interrupt_requested,
    may_still_execute,
    report_ended,
    set_thread_status,
)
from aegra_api.services.streaming_service import streaming_service
from aegra_api.services.webhook_delivery import RunOutcome
from aegra_api.services.webhook_policy import ensure_webhook_allowed
from aegra_api.settings import settings
from aegra_api.utils.assistants import resolve_assistant_id
from aegra_api.utils.jsonb import jsonb_patch, jsonb_shallow_merge
from aegra_api.utils.run_utils import _merge_jsonb, map_command_to_langgraph

logger = structlog.getLogger(__name__)


# The interrupt reaches the client (via the broker/SSE) before the run executor
# commits thread_status="interrupted" in finalize_run. A client that resumes the
# instant it sees the interrupt can beat that commit, so after the first read poll
# a few times on FRESH sessions (each a new snapshot that sees the commit) before
# rejecting — otherwise a valid resume races to a spurious 400.
_RESUME_SETTLE_ATTEMPTS = 10
_RESUME_SETTLE_INTERVAL_SECONDS = 0.1


async def _validate_resume_command(
    session: AsyncSession, thread_id: str, command: dict[str, Any] | None, user: User
) -> None:
    """Validate a command: its shape, and that a ``resume`` targets a paused thread. Whether other input
    may start on a paused thread is decided by the admission gate, under the thread lock."""
    if command is not None:
        # Reject a malformed command shape up front (e.g. {'goto': [0]}) so it can't bypass the
        # gate and crash to 'error' mid-run — which on a paused thread would corrupt the HITL pause.
        try:
            map_command_to_langgraph(command)
        except (TypeError, KeyError, ValueError, AttributeError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid command: {exc}") from exc
    if not _is_resume(command):
        return

    thread_stmt = select(ThreadORM).where(ThreadORM.thread_id == thread_id, ThreadORM.user_id == user.identity)
    thread = await session.scalar(thread_stmt)
    if not thread:
        raise HTTPException(404, f"Thread '{thread_id}' not found")
    status = thread.status
    if status != "interrupted":
        # Not interrupted on the request session's snapshot — poll fresh sessions in
        # case finalize_run's commit is still in flight.
        maker = _get_session_maker()
        for _ in range(_RESUME_SETTLE_ATTEMPTS):
            await asyncio.sleep(_RESUME_SETTLE_INTERVAL_SECONDS)
            async with maker() as fresh:
                fresh_thread = await fresh.scalar(thread_stmt)
            if fresh_thread is not None and fresh_thread.status == "interrupted":
                status = "interrupted"
                break
    if status != "interrupted":
        raise HTTPException(400, "Cannot resume: thread is not in interrupted state")


_THREAD_NAME_MAX_LENGTH = 100


def _resolve_content_text(content: Any) -> str:
    """Extract plain text from a message content field.

    Handles both plain strings and list-of-blocks format used by some SDKs::

        [{"type": "text", "text": "Hello world"}]
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                if isinstance(text, str):
                    parts.append(text)
        return " ".join(parts)
    return ""


def _extract_thread_name(input_data: Any) -> str:
    """Derive a thread name from the first human message in the run input.

    Supports the common ``{"messages": [{"role": "human", "content": "..."}]}``
    shape emitted by agent-chat-ui, LangGraph Studio, and the JS/Python SDKs.
    Also handles list-of-blocks content from OpenAI-compatible APIs.
    Returns an empty string when no suitable message is found.
    """
    if not isinstance(input_data, dict):
        return ""
    messages = input_data.get("messages")
    if not isinstance(messages, list) or not messages:
        return ""
    _HUMAN_ROLES = {"human", "user"}
    for msg in messages:
        raw_content: Any = None
        role: str | None = None
        if isinstance(msg, dict):
            role_val = msg.get("role")
            role = role_val if isinstance(role_val, str) else None
            if role is None:
                type_val = msg.get("type")
                role = type_val if isinstance(type_val, str) else None
            raw_content = msg.get("content")
        elif hasattr(msg, "content"):
            raw_content = getattr(msg, "content", None)
            msg_type = getattr(msg, "type", None)
            role = msg_type if isinstance(msg_type, str) else None
        if role not in _HUMAN_ROLES:
            continue
        text = _resolve_content_text(raw_content)
        if text.strip():
            name = text.strip()
            if len(name) > _THREAD_NAME_MAX_LENGTH:
                return name[:_THREAD_NAME_MAX_LENGTH].rsplit(" ", 1)[0] + "..."
            return name
    return ""


async def update_thread_metadata(
    session: AsyncSession,
    thread_id: str,
    assistant_id: str,
    graph_id: str,
    *,
    user_id: str,
    input_data: Any = None,
) -> None:
    """Update thread metadata with assistant and graph information.

    If thread doesn't exist, auto-creates it.
    When *input_data* is provided and the thread has no name yet, the first
    human message content is used as ``thread_name``.
    Does NOT commit — the caller controls the transaction boundary.
    """
    # This read decides whether to auto-create; the update below merges in the
    # database, so a PATCH /threads/{id} racing this run cannot drop the keys
    # written here (or have its own dropped).
    thread = await session.scalar(select(ThreadORM).where(ThreadORM.thread_id == thread_id))
    # Another user can create this id after the route's ownership check; the run must not land on it.
    if thread is not None and thread.user_id != user_id:
        raise HTTPException(404, f"Thread '{thread_id}' not found")

    thread_name = _extract_thread_name(input_data)

    if not thread:
        metadata = {
            "owner": user_id,
            "assistant_id": str(assistant_id),
            "graph_id": graph_id,
            "thread_name": thread_name,
        }

        # Let the primary key arbitrate two first runs racing on a new thread_id: the loser waits
        # for the winner's commit and falls through to the merge, and the gate then sees its run.
        insert_stmt = (
            pg_insert(ThreadORM)
            .values(
                thread_id=thread_id,
                status="idle",
                metadata_json=metadata,
                user_id=user_id,
            )
            .on_conflict_do_nothing(index_elements=["thread_id"])
            .returning(ThreadORM.thread_id)
        )
        inserted = (await session.scalars(insert_stmt)).first()
        if inserted is not None:
            return
        # Lost the race: the thread exists now and may be someone else's; the owner-scoped
        # update below answers 404 then.

    patches: list[ColumnElement[Any]] = [
        jsonb_patch({"assistant_id": str(assistant_id), "graph_id": graph_id}, "metadata_patch")
    ]
    if thread_name:
        # Only name a thread that has no name yet. The condition is evaluated at
        # write time against the row the UPDATE locks, not against the read above.
        patches.append(
            case(
                (
                    func.coalesce(ThreadORM.metadata_json["thread_name"].astext, "") == "",
                    jsonb_patch({"thread_name": thread_name}, "thread_name_patch"),
                ),
                else_=literal_column("'{}'::jsonb"),
            )
        )

    result = cast(
        CursorResult,
        await session.execute(
            update(ThreadORM)
            .where(ThreadORM.thread_id == thread_id, ThreadORM.user_id == user_id)
            .values(
                metadata_json=jsonb_shallow_merge(ThreadORM.metadata_json, *patches),
                updated_at=datetime.now(UTC),
            )
            .execution_options(synchronize_session=False)
        ),
    )
    # The thread was deleted (and maybe recreated by another user) since the read above.
    if result.rowcount == 0:
        raise HTTPException(404, f"Thread '{thread_id}' not found")


def _format_context_errors(graph_id: str, errors: list[dict[str, Any]]) -> str:
    """One-line 422 message naming each field that failed validation."""
    parts = [f"{'.'.join(str(p) for p in entry['loc'])}: {entry['msg']}" for entry in errors]
    return f"Invalid context for graph '{graph_id}': " + "; ".join(parts)


def _validate_context_against_graph(context: dict[str, Any], graph_id: str) -> None:
    """Reject a context that is not the graph's declared ``ServerRuntime[T]`` type.

    Runs before anything is persisted or enqueued, so it fails as a 422 rather than as a failed run.
    """
    try:
        validate_context(context, graph_id)
    except ContextValidationError as exc:
        raise DetailedHTTPException(
            422,
            detail=_format_context_errors(graph_id, exc.errors),
            details={"errors": exc.errors},
        ) from exc


def _resolve_checkpoint(request: RunCreate) -> dict[str, Any] | None:
    """Fold the top-level ``checkpoint_id`` into ``checkpoint``; ``checkpoint`` keys win."""
    if request.checkpoint_id is None:
        return request.checkpoint
    return {"checkpoint_id": str(request.checkpoint_id), **(request.checkpoint or {})}


def _is_resume(command: dict[str, Any] | None) -> bool:
    """Key presence, not a non-None value: {'resume': None} must be gated as a resume attempt too, or it
    slips through and errors out mid-run on whatever thread it hits."""
    return command is not None and "resume" in command


def _is_state_op(command: dict[str, Any] | None) -> bool:
    """A deliberate update/goto, with LangGraph's truthiness: an empty one produces no writes and would
    crash a paused thread to 'error', so it does not count."""
    return bool(command and (command.get("update") or command.get("goto")))


def _is_resume_run(run: RunORM) -> bool:
    """Whether a run row was created to resume a HITL interrupt (command bears a resume key)."""
    params = run.execution_params or {}
    command = (params.get("execution") or {}).get("command")
    return isinstance(command, dict) and _is_resume(command)


class Admission(NamedTuple):
    """The gate's decision for a new run."""

    should_run: bool  # start now; otherwise park it as ``queued``
    cancel_ids: list[str]  # pre-empted runs: stop their task (if any) and close their stream after commit
    rollback_target: str | None  # the pre-empted run a rollback forks from
    ended: list[EndedRun]  # runs the gate made terminal itself: report them after commit


async def _apply_multitask_strategy(
    session: AsyncSession,
    thread_id: str,
    strategy: str,
    user: User,
    *,
    is_resume: bool = False,
    may_run_on_pause: bool = False,
) -> Admission:
    """Resolve a new run against the thread's in-flight runs under thread-then-run ``FOR UPDATE``
    locks (matching finalize_run). ``may_run_on_pause``: a resume or an update/goto command, which may
    start on a thread paused on a human-in-the-loop interrupt under the ``reject`` policy."""
    await session.execute(
        select(ThreadORM.thread_id)
        .where(ThreadORM.thread_id == thread_id, ThreadORM.user_id == user.identity)
        .with_for_update()
    )
    if not may_run_on_pause and settings.multitask.MULTITASK_PAUSED_THREAD_POLICY == "reject":
        # Fresh input would consume the pending interrupt. Under ``admit`` it goes through: LangGraph
        # restarts from __start__ and drops the interrupt. Under the lock the pause is final.
        thread_status = await session.scalar(
            select(ThreadORM.status).where(ThreadORM.thread_id == thread_id, ThreadORM.user_id == user.identity)
        )
        if thread_status == "interrupted":
            raise HTTPException(
                409,
                "Thread is paused on a human-in-the-loop interrupt; resume it with "
                "command={'resume': ...} instead of starting a new run",
            )
    active = (
        await session.scalars(
            select(RunORM)
            .where(
                RunORM.thread_id == thread_id,
                RunORM.user_id == user.identity,
                RunORM.status.in_(OPEN_RUN_STATES),
            )
            .order_by(RunORM.created_at.asc())
            .with_for_update()
        )
    ).all()
    if is_resume:
        # A resume skips merely-queued runs (it alone can clear a HITL pause) but serializes
        # behind running/pending ones, which under the lock also rejects a second concurrent resume.
        if any(run.status in ACTIVE_RUN_STATES for run in active):
            raise HTTPException(status_code=409, detail=f"Thread '{thread_id}' already has an active run")
        return Admission(True, [], None, [])
    if not active:
        return Admission(True, [], None, [])

    if strategy == "reject":
        raise HTTPException(status_code=409, detail=f"Thread '{thread_id}' already has an active run")
    if strategy == "enqueue":
        return Admission(False, [], None, [])

    # interrupt / rollback: abandon the active run and everything queued behind it. The new run
    # starts now unless a pre-empted run is still executing, then as soon as it exits.
    cancel_ids: list[str] = []
    ended: list[EndedRun] = []
    rollback_target: str | None = None
    wait_for_running = False
    now = datetime.now(UTC)
    for run in active:
        cancel_ids.append(run.run_id)
        if run.status == QUEUED_RUN_STATE:
            # Parked behind the active run: drop it so it does not execute after the new run.
            ended.append(_end_locked_run(run, now))
            continue
        if _is_resume_run(run):
            # Cancelling an in-flight resume and running fresh input would land the new
            # run on the pending-interrupt checkpoint, silently consuming the HITL pause.
            raise HTTPException(
                status_code=409,
                detail="Thread has a resume in flight for a pending interrupt; "
                "wait for it to settle instead of pre-empting it",
            )
        # The rollback target is the run that actually executed, never a queued one.
        if strategy == "rollback" and rollback_target is None:
            rollback_target = run.run_id
        if run.status == "running" and may_still_execute(run):
            # It keeps the thread until its task exits and finalizes it; the stamp backs up the cancel.
            # An expired claim counts too: the worker may be late, not dead (the reaper ends a dead one).
            mark_interrupt_requested(run, now=now)
            wait_for_running = True
            continue
        # Never started (its start CAS fails once this commits) or no task and no worker claim:
        # nothing can still write for it, so it is interrupted here and nobody waits for it.
        ended.append(_end_locked_run(run, now))
    return Admission(not wait_for_running, cancel_ids, rollback_target, ended)


def _end_locked_run(run: RunORM, now: datetime) -> EndedRun:
    """The gate's terminal write, on a row it holds ``FOR UPDATE``: the run ends ``interrupted`` with
    any claim dropped (as ``end_runs`` writes it), to be reported once the gate commits."""
    run.status = "interrupted"
    run.claimed_by = None
    run.lease_expires_at = None
    run.updated_at = now
    return ended_run_of(run)


_DURABILITY_ADAPTER: TypeAdapter[Durability] = TypeAdapter(Durability)


@cache
def get_default_durability() -> Durability | None:
    """Server-wide durability: AEGRA_CHECKPOINT_DURABILITY wins over aegra.json checkpointer.durability.

    None when neither is set, so runs keep LangGraph's own default. An invalid
    value raises; the lifespan resolves this at startup so a typo fails the boot.
    """
    raw: object = settings.checkpointer.AEGRA_CHECKPOINT_DURABILITY
    source = "AEGRA_CHECKPOINT_DURABILITY"
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        checkpointer_config = load_checkpointer_config()
        raw = checkpointer_config.get("durability") if checkpointer_config else None
        source = "checkpointer.durability"
    if raw is None:
        return None
    try:
        return _DURABILITY_ADAPTER.validate_python(raw.strip() if isinstance(raw, str) else raw)
    except ValidationError:
        raise ValueError(f"{source} must be 'sync', 'async' or 'exit', got {raw!r}") from None


def _resolve_durability(request: RunCreate) -> Durability | None:
    """Per-run durability, then the deprecated checkpoint_during alias, then the server default."""
    if request.durability is not None:
        return request.durability
    if request.checkpoint_during is not None:
        return "async" if request.checkpoint_during else "exit"
    return get_default_durability()


async def _authorize_create_run(user: User, thread_id: str | None, request: RunCreate) -> None:
    """Authorize threads.create_run and merge config/context overrides into request.

    Handler-returned filter dict wins; otherwise fall back to in-place value mutations.
    ``thread_id`` is None for a stateless cron, whose thread is minted at each firing.
    """
    ctx = build_auth_context(user, "threads", "create_run")
    value = {**request.model_dump(), "thread_id": thread_id}
    filters = await handle_event(ctx, value)

    source = filters if filters is not None else value
    config_overrides = source.get("config")
    if isinstance(config_overrides, dict):
        request.config = {**(request.config or {}), **config_overrides}
    context_overrides = source.get("context")
    if isinstance(context_overrides, dict):
        request.context = {**(request.context or {}), **context_overrides}


async def _apply_create_run_auth(
    user: User, thread_id: str, request: RunCreate, *, session: AsyncSession, thread_exists: bool
) -> None:
    """Authorize threads.create_run (merging its overrides), assistants.read, and threads.read on an existing thread."""
    await _authorize_create_run(user, thread_id, request)

    # Creating a run also reads its assistant, so per-assistant handler rules
    # apply here exactly as they do in the cron-create chain.
    await _authorize_assistant_read(user, request.assistant_id, session=session)

    # A run returns and streams its thread's state, so a threads.read filter hiding the thread must stop it.
    # A new thread (stateless runs, first run on an id) has nothing to hide.
    if not thread_exists:
        return
    filters = await handle_event(build_auth_context(user, "threads", "read"), {"thread_id": thread_id})
    await ensure_thread_visible(thread_id, user, filters, session=session)


async def _authorize_assistant_read(user: User, assistant_id: str, *, session: AsyncSession | None = None) -> None:
    """Dispatch assistants.read and 404 when its filter hides the assistant, as GET /assistants/{id} does."""
    filters = await handle_event(build_auth_context(user, "assistants", "read"), {"assistant_id": assistant_id})
    auth_filter = build_metadata_filter(AssistantORM.metadata_dict, filters)
    if auth_filter is None:
        return
    resolved_id = resolve_assistant_id(str(assistant_id), get_langgraph_service().list_graphs())
    stmt = select(AssistantORM.assistant_id).where(
        AssistantORM.assistant_id == resolved_id,
        or_(AssistantORM.user_id == user.identity, AssistantORM.user_id == SYSTEM_USER_ID),
        auth_filter,
    )
    if await scalar_in_session(stmt, session) is None:
        raise HTTPException(404, f"Assistant '{assistant_id}' not found")


async def _prepare_run(
    session: AsyncSession,
    thread_id: str,
    request: RunCreate,
    user: User,
    *,
    initial_status: str,
    event_streaming_v2: bool = False,
    validate_webhook: bool = True,
) -> tuple[str, Run, RunJob]:
    """Shared run-creation logic used by create, stream, and wait endpoints.

    Validates inputs, resolves the assistant, persists the RunORM record,
    builds a RunJob, submits it to the executor, and returns the triple
    ``(run_id, run_model, job)``. Cron fires pass ``validate_webhook=False``:
    their webhook passed at cron create/update and is re-checked before each call,
    so a later policy change skips the call instead of blocking the run.
    """
    if validate_webhook:
        await ensure_webhook_allowed(request.webhook)
    await _validate_resume_command(session, thread_id, request.command, user)

    run_id = str(uuid4())
    langgraph_service = get_langgraph_service()
    logger.info(
        "Scheduling run",
        run_id=run_id,
        thread_id=thread_id,
        user_id=user.identity,
        status=initial_status,
    )

    # Resolve assistant / graph
    requested_id = str(request.assistant_id)
    available_graphs = langgraph_service.list_graphs()
    resolved_assistant_id = resolve_assistant_id(requested_id, available_graphs)

    # Config / context merging
    config = request.config or {}
    context = request.context or {}
    configurable = config.get("configurable", {})
    if not isinstance(configurable, dict):
        raise HTTPException(status_code=422, detail="`config.configurable` must be a mapping")

    context_from_configurable = not context
    if context_from_configurable:
        context = configurable.copy()

    assistant_stmt = select(AssistantORM).where(
        AssistantORM.assistant_id == resolved_assistant_id,
        or_(AssistantORM.user_id == user.identity, AssistantORM.user_id == SYSTEM_USER_ID),
    )
    assistant = await session.scalar(assistant_stmt)
    if not assistant:
        raise HTTPException(404, f"Assistant '{request.assistant_id}' not found")

    config = _merge_jsonb(assistant.config, config)
    if context_from_configurable:
        context = restrict_to_declared_context(context, assistant.graph_id)
    context = _merge_jsonb(assistant.context, context)

    # Validate the assistant's graph exists
    available_graphs = langgraph_service.list_graphs()
    if assistant.graph_id not in available_graphs:
        raise HTTPException(404, f"Graph '{assistant.graph_id}' not found for assistant")

    # Before the gate: a rejected context must not pre-empt or park anything.
    _validate_context_against_graph(context, assistant.graph_id)

    await update_thread_metadata(
        session, thread_id, assistant.assistant_id, assistant.graph_id, user_id=user.identity, input_data=request.input
    )

    # Resolve double-texting: run now, queue behind the active run, reject, or
    # interrupt/rollback the active run. None defaults to enqueue.
    strategy = request.multitask_strategy or MULTITASK_DEFAULT
    is_resume = _is_resume(request.command)
    may_run_on_pause = is_resume or _is_state_op(request.command)
    admission = await _apply_multitask_strategy(
        session, thread_id, strategy, user, is_resume=is_resume, may_run_on_pause=may_run_on_pause
    )
    should_run, cancel_ids, rollback_target = admission.should_run, admission.cancel_ids, admission.rollback_target
    run_status = initial_status if should_run else QUEUED_RUN_STATE
    if should_run:
        # A parked run leaves the thread status alone: it is busy with the run ahead of it, or
        # paused on an interrupt that a queued run must not look like it has cleared.
        await set_thread_status(session, thread_id, "busy")

    # rollback only makes sense for a fresh dict-input run (not a resume/command
    # or an explicit client checkpoint, which target state themselves).
    rollback_target_run_id = (
        rollback_target
        if strategy == "rollback"
        and rollback_target is not None
        and isinstance(request.input, dict)
        and request.command is None
        and request.checkpoint is None
        and request.checkpoint_id is None
        else None
    )

    # Build the RunJob before persisting so we can store execution_params
    now = datetime.now(UTC)
    job = RunJob(
        identity=RunIdentity(
            run_id=run_id,
            thread_id=thread_id,
            graph_id=assistant.graph_id,
            assistant_id=resolved_assistant_id,
            created_at=now,
        ),
        user=user,
        execution=RunExecution(
            input_data=request.input,  # preserve None so LangGraph resumes from checkpoint
            config=config,
            context=context,
            stream_mode=request.stream_mode,
            checkpoint=_resolve_checkpoint(request),
            command=request.command,
            durability=_resolve_durability(request),
            event_streaming_v2=event_streaming_v2,
            rollback_target_run_id=rollback_target_run_id,
        ),
        behavior=RunBehavior(
            interrupt_before=request.interrupt_before,
            interrupt_after=request.interrupt_after,
            multitask_strategy=request.multitask_strategy,
            subgraphs=request.stream_subgraphs or False,
            webhook=request.webhook or None,
        ),
        run_metadata=request.metadata or {},
    )

    # Persist run record with trace metadata for worker observability.
    # The correlation_id from the HTTP request is stored so workers can
    # link their logs and spans back to the original request.
    exec_params = job.to_execution_params()
    exec_params["trace"] = {
        "correlation_id": correlation_id.get(""),
        "user_id": user.identity,
        "thread_id": thread_id,
        "graph_id": assistant.graph_id,
    }
    if not should_run and (may_run_on_pause or strategy in ("interrupt", "rollback")):
        # A pre-emption's replacement was admitted before the run it pre-empted could pause, so it
        # still starts if that run pauses; an update/goto may start on a pause anyway.
        exec_params[RUNS_ON_PAUSE_KEY] = True

    run_orm = RunORM(
        run_id=run_id,
        thread_id=thread_id,
        assistant_id=resolved_assistant_id,
        status=run_status,
        input=request.input,  # preserve None for checkpoint-only resume; matches RunExecution.input_data
        config=config,
        context=context,
        user_id=user.identity,
        created_at=now,
        updated_at=now,
        output=None,
        error_message=None,
        execution_params=exec_params,
    )
    session.add(run_orm)
    await session.commit()
    # This commit ended the runs the gate interrupted itself (parked, never started, executor gone).
    report_ended(admission.ended, RunOutcome(status="interrupted"))

    run = Run.model_validate(run_orm)

    # After commit, since a live run's finalize needs the thread lock. Every pre-empted run's stream is
    # closed here: one that never gets a task has nobody else to close it.
    for cancelled_id in cancel_ids:
        await streaming_service.cancel_run(cancelled_id)
        try:
            await streaming_service.signal_run_cancelled(cancelled_id)
        except (RedisError, OSError):
            logger.exception("Failed to close a pre-empted run's stream", run_id=cancelled_id)

    if should_run:
        await executor.submit(job)
        logger.info("Submitted run to executor", run_id=run_id)
    elif cancel_ids:
        logger.info("Run parked until pre-empted run exits", run_id=run_id, thread_id=thread_id)
    else:
        logger.info("Run queued behind active run", run_id=run_id, thread_id=thread_id)

    return run_id, run, job
