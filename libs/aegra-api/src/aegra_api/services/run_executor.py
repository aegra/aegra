"""Graph run execution logic.

Single source of truth for executing a graph run. Both LocalExecutor
(asyncio.create_task) and WorkerExecutor (Redis BLPOP) call
`execute_run`. All database and broker interactions are delegated to
`run_status` and `streaming_service` respectively.
"""

import asyncio
from datetime import UTC, datetime
from typing import Any

import structlog
from sqlalchemy.exc import SQLAlchemyError

from aegra_api.core.active_runs import active_runs, executing_runs
from aegra_api.core.auth_ctx import with_auth_ctx
from aegra_api.core.redis_manager import redis_manager
from aegra_api.models.auth import User
from aegra_api.models.run_job import RunJob
from aegra_api.observability.otel import flush_otel_spans
from aegra_api.services.broker import broker_manager
from aegra_api.services.event_streaming.native_stream import stream_native_v3_events
from aegra_api.services.graph_streaming import stream_graph_events
from aegra_api.services.langgraph_service import create_run_config, create_thread_config, get_langgraph_service
from aegra_api.services.run_status import (
    dispatch_next_queued_run,
    finalize_run,
    get_run_status,
    is_run_finished,
    start_run,
)
from aegra_api.services.streaming_service import streaming_service
from aegra_api.services.thread_state_service import ThreadStateService, ThreadValues
from aegra_api.services.webhook_delivery import finish_executing
from aegra_api.settings import settings
from aegra_api.utils.run_utils import map_command_to_langgraph

logger = structlog.getLogger(__name__)

_thread_state_service = ThreadStateService()

_DEFAULT_STREAM_MODES = ["values"]

# Cancellation provenance prevents infrastructure stops from looking user-initiated.
_lease_loss_cancellations: set[str] = set()
_shutdown_cancellations: set[str] = set()
_timeout_cancellations: set[str] = set()

_TIMEOUT_ERROR = "Job exceeded maximum execution time"
_TIMEOUT_SAFE_MESSAGE = "TimeoutError: execution failed"


async def execute_run(job: RunJob, *, owner: str | None = None) -> None:
    """Execute a graph run, stream events to the broker, and update DB.

    Handles the full lifecycle: status transitions, event streaming,
    interrupt detection, cancellation, and error signaling. ``owner`` is the
    worker holding the run's claim (None in dev mode): the run starts and ends
    only while no other worker holds it.
    """
    run_id = job.identity.run_id
    thread_id = job.identity.thread_id
    user_id = job.user.identity
    resumes_elsewhere = False
    finalized = False
    # What the completion webhook reports; partial values survive a failed run.
    result = _GraphResult()
    started_at: datetime | None = None
    executing_runs.add(run_id)

    try:
        if not await start_run(run_id, user_id=user_id, owner=owner):
            # Ended or pre-empted before it started. A pre-empted run is still active and only this task
            # ends it; for an ended one the finalize is a no-op. Either way it promotes a parked replacement.
            logger.info("Run ended or pre-empted before execution started", run_id=run_id)
            finalized = await _finalize(
                run_id,
                thread_id,
                user_id=user_id,
                status="interrupted",
                thread_status="idle",
                output={},
                webhook_job=job,
                owner=owner,
            )
            if not finalized and await _held_elsewhere(run_id, owner):
                resumes_elsewhere = True
                return
            await _best_effort_signal(streaming_service.signal_run_cancelled, run_id)
            return
        started_at = datetime.now(UTC)

        final_output = await _stream_graph(job, result)

        if final_output.has_interrupt:
            finalized = await _finalize(
                run_id,
                thread_id,
                user_id=user_id,
                status="interrupted",
                thread_status="interrupted",
                output=final_output.data,
                webhook_job=job,
                owner=owner,
                thread_values=result.thread_values,
            )
        else:
            finalized = await _finalize(
                run_id,
                thread_id,
                user_id=user_id,
                status="success",
                thread_status="idle",
                output=final_output.data,
                webhook_job=job,
                owner=owner,
                thread_values=result.thread_values,
            )

    except asyncio.CancelledError:
        if run_id in _lease_loss_cancellations:
            resumes_elsewhere = True
            logger.info("Lease-loss cancel, skipping finalize", run_id=run_id)
            # The reaper owns this run now (re-enqueued or failed): a no-op while it is pending
            # again, otherwise this promotes a parked replacement sooner than the next sweep.
            await dispatch_next_queued_run(thread_id)
        elif run_id in _shutdown_cancellations:
            # Drain cancel: the run goes back to the queue, so finalizing here
            # would destroy work a plain crash (SIGKILL) recovers (#474).
            resumes_elsewhere = True
            logger.info("Shutdown drain cancel, skipping finalize for requeue", run_id=run_id)
        elif run_id in _timeout_cancellations:
            finalized = await _finalize(
                run_id,
                thread_id,
                user_id=user_id,
                status="error",
                thread_status="error",
                output={},
                error=_TIMEOUT_ERROR,
                error_type="TimeoutError",
                webhook_job=job,
                owner=owner,
                thread_values=result.thread_values,
            )
            if finalized:
                await _best_effort_signal(
                    streaming_service.signal_run_error,
                    run_id,
                    _TIMEOUT_SAFE_MESSAGE,
                    "TimeoutError",
                )
        else:
            finalized = await _finalize(
                run_id,
                thread_id,
                user_id=user_id,
                status="interrupted",
                thread_status="idle",
                output={},
                webhook_job=job,
                owner=owner,
                thread_values=result.thread_values,
            )
            if finalized:
                await _best_effort_signal(streaming_service.signal_run_cancelled, run_id)
        raise
    except Exception as exc:
        logger.exception("Run failed", run_id=run_id)
        safe_message = f"{type(exc).__name__}: execution failed"
        finalized = await _finalize(
            run_id,
            thread_id,
            user_id=user_id,
            status="error",
            thread_status="error",
            output={},
            error=str(exc),
            error_type=type(exc).__name__,
            webhook_job=job,
            thread_values=result.thread_values,
            owner=owner,
        )
        if finalized:
            await _best_effort_signal(streaming_service.signal_run_error, run_id, safe_message, type(exc).__name__)
    else:
        if finalized:
            status = "interrupted" if final_output.has_interrupt else "success"
            await _best_effort_signal(_signal_end_event, run_id, status)
    finally:
        _lease_loss_cancellations.discard(run_id)
        _shutdown_cancellations.discard(run_id)
        _timeout_cancellations.discard(run_id)
        active_runs.pop(run_id, None)
        finish_executing(job, values=result.state, run_started_at=started_at)
        # A run refused before it started was checked where it was refused.
        if not resumes_elsewhere and not finalized and started_at is not None:
            resumes_elsewhere = await _held_elsewhere(run_id, owner)
        if not resumes_elsewhere:
            await streaming_service.cleanup_run(run_id)
            await _signal_run_done(run_id)
            await _best_effort_flush(run_id)


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


_pending_finalizes: set[asyncio.Task[bool]] = set()


async def _held_elsewhere(run_id: str, owner: str | None) -> bool:
    """After a worker's start or finalize was refused: true while the run is still open, so another
    worker took it over after this one's lease lapsed. Its stream is then that worker's to signal
    and clean up."""
    if owner is None:
        return False
    try:
        return not await is_run_finished(run_id)
    except (SQLAlchemyError, OSError):
        logger.warning("Could not read run status after a refused write", run_id=run_id)
        return False


async def _finalize(
    run_id: str,
    thread_id: str,
    *,
    user_id: str,
    status: str,
    thread_status: str,
    webhook_job: RunJob | None,
    output: Any = None,
    error: str | None = None,
    error_type: str = "Error",
    thread_values: ThreadValues | None = None,
    owner: str | None = None,
) -> bool:
    """``finalize_run`` shielded from task cancellation: a stop request landing mid-finalize must
    not abort the write, since once the task has exited nothing else terminalizes the row."""
    pending = asyncio.ensure_future(
        finalize_run(
            run_id,
            thread_id,
            user_id=user_id,
            status=status,
            thread_status=thread_status,
            webhook_job=webhook_job,
            output=output,
            error=error,
            error_type=error_type,
            thread_values=thread_values,
            owner=owner,
        )
    )
    _pending_finalizes.add(pending)
    pending.add_done_callback(_pending_finalizes.discard)
    return await asyncio.shield(pending)


async def await_pending_finalizes() -> None:
    """Executor shutdown hook: a shielded finalize outlives its cancelled task, so wait for it here."""
    if _pending_finalizes:
        await asyncio.gather(*list(_pending_finalizes), return_exceptions=True)


async def _best_effort_flush(run_id: str) -> None:
    """Flush OTEL after cleanup and completion signaling without disrupting either."""
    try:
        flushed = await asyncio.to_thread(flush_otel_spans)
        if not flushed:
            logger.warning("OTEL span flush incomplete (some spans may be lost)", run_id=run_id)
    except asyncio.CancelledError:
        logger.warning("OTEL span flush cancelled (best-effort)", run_id=run_id)
    except Exception:
        logger.warning("OTEL span flush failed (best-effort)", run_id=run_id, exc_info=True)


async def _best_effort_signal(fn: Any, *args: Any) -> None:
    """Call a signaling function, logging but not raising on failure.

    Signaling (end events, cancel/error notifications) must not override
    an already-committed DB status if it fails.
    """
    try:
        await fn(*args)
    except Exception:
        logger.warning("Signal failed (best-effort, DB status already committed)", fn=getattr(fn, "__name__", repr(fn)))


class _GraphResult:
    """Accumulates output and interrupt state during graph streaming."""

    __slots__ = ("data", "has_interrupt", "state", "thread_values")

    def __init__(self) -> None:
        self.data: Any = {}
        self.has_interrupt: bool = False
        # Graph state for the completion webhook; None until one is seen or read.
        self.state: dict[str, Any] | None = None
        # Latest checkpoint for the thread cache; None leaves the cache as it was.
        self.thread_values: ThreadValues | None = None


def _is_state(data: Any) -> bool:
    # Interrupt notices are re-emitted as values events but carry no state.
    return isinstance(data, dict) and set(data) != {"__interrupt__"}


async def _stream_graph(job: RunJob, result: _GraphResult | None = None) -> _GraphResult:
    """Load the graph, stream events to the broker, return final output.

    Pass *result* to keep the values streamed so far when the run fails midway.
    """
    run_config = _build_run_config(job)
    execution_input = _resolve_input(job)
    stream_modes = _resolve_stream_modes(job.execution.stream_mode)

    langgraph_service = get_langgraph_service()
    result = result if result is not None else _GraphResult()

    async with (
        langgraph_service.get_graph(
            job.identity.graph_id,
            config=run_config,
            access_context="threads.create_run",
            user=job.user,
            context=job.execution.context,
        ) as graph,
        with_auth_ctx(job.user, job.user.permissions),  # type: ignore[arg-type]
    ):
        # Fork from the checkpoint preceding the target run so its writes are reverted and the
        # graph re-enters via __start__; no checkpoints are deleted.
        if job.execution.rollback_target_run_id and not run_config.get("configurable", {}).get("checkpoint_id"):
            if await _has_own_checkpoints(graph, job):
                # A retry (worker crash, drain): resume from this run's own last checkpoint; forking
                # again would discard that progress and leave the first attempt as a dead branch.
                logger.info("Rollback run retried; resuming from its own checkpoints", run_id=job.identity.run_id)
                base = None
            else:
                base = await _rollback_fork_base(graph, job)
            if base is not None:
                run_config.setdefault("configurable", {})["checkpoint_id"] = base
                logger.info(
                    "Rollback fork from base checkpoint",
                    run_id=job.identity.run_id,
                    base_checkpoint_id=base,
                )
            else:
                logger.info(
                    "Rollback has no earlier checkpoint to fork from; continuing on the current state",
                    run_id=job.identity.run_id,
                )

        try:
            if job.execution.event_streaming_v2:
                await _stream_native_v2(job, graph, execution_input, run_config, result)
            else:
                await _stream_legacy(job, graph, execution_input, run_config, stream_modes, result)
        finally:
            # Also after a failure or cancel, so the cache shows what the run checkpointed before it stopped.
            # Thread config, not run_config: a run forked from an old checkpoint must read the newest one.
            result.thread_values = await _thread_state_service.read_thread_values(
                graph, create_thread_config(job.identity.thread_id, job.user), job.identity.thread_id
            )
        # The webhook reports checkpointed values whichever stream modes the client chose; else the streamed ones.
        if job.behavior.webhook and result.thread_values is not None:
            result.state = result.thread_values.values

    return result


async def _stream_legacy(
    job: RunJob,
    graph: Any,
    execution_input: Any,
    run_config: dict[str, Any],
    stream_modes: list[str],
    result: _GraphResult,
) -> None:
    """Stream via the v1 producer (legacy SSE endpoints)."""
    run_id = job.identity.run_id
    async for event_type, event_data in stream_graph_events(
        graph=graph,
        input_data=execution_input,
        config=run_config,
        stream_mode=stream_modes,
        context=job.execution.context,
        subgraphs=job.behavior.subgraphs,
        durability=job.execution.durability,
        on_checkpoint=lambda _: None,
        on_task_result=lambda _: None,
    ):
        event_id = await broker_manager.allocate_event_id(run_id)
        await streaming_service.put_to_broker(run_id, event_id, (event_type, event_data))

        if isinstance(event_data, dict) and "__interrupt__" in event_data:
            result.has_interrupt = True
        if event_type.startswith("values"):
            result.data = event_data
        if event_type == "values" and _is_state(event_data):
            result.state = event_data


async def _stream_native_v2(
    job: RunJob,
    graph: Any,
    execution_input: Any,
    run_config: dict[str, Any],
    result: _GraphResult,
) -> None:
    """Stream via the native v3 protocol producer (Agent Protocol v2).

    Each native event goes into the broker as ``(method, protocol_event)``.
    Interrupts ride on a ``values`` event's ``params.interrupts``; the final
    state is the last ``values`` event's ``params.data``.
    """
    run_id = job.identity.run_id
    async for method, event in stream_native_v3_events(
        graph=graph,
        input_data=execution_input,
        config=run_config,
        context=job.execution.context,
        durability=job.execution.durability,
    ):
        event_id = await broker_manager.allocate_event_id(run_id)
        await streaming_service.put_to_broker(run_id, event_id, (method, event))

        params = event.get("params", {})
        data = params.get("data")
        # Interrupts ride on values.params.interrupts, or as an __interrupt__ key
        # in a values/updates payload (the path session.py routes to input.requested).
        if params.get("interrupts") or (isinstance(data, dict) and "__interrupt__" in data):
            result.has_interrupt = True
        # A scalar-root graph streams scalar values; they are its output as is.
        if method == "values" and "data" in params:
            result.data = data
            if _is_state(data):
                result.state = data


def _build_run_config(job: RunJob) -> dict[str, Any]:
    """Assemble the LangGraph run config from a RunJob."""
    config = create_run_config(
        job.identity.run_id,
        job.identity.thread_id,
        job.user,
        assistant_id=job.identity.assistant_id,
        graph_id=job.identity.graph_id,
        additional_config=job.execution.config,
        checkpoint=job.execution.checkpoint,
    )
    if job.behavior.interrupt_before is not None:
        items = job.behavior.interrupt_before
        config["interrupt_before"] = items if isinstance(items, list) else [items]
    if job.behavior.interrupt_after is not None:
        items = job.behavior.interrupt_after
        config["interrupt_after"] = items if isinstance(items, list) else [items]
    return config


async def _rollback_fork_base(graph: Any, job: RunJob) -> str | None:
    """Checkpoint this rollback run forks from, or None to run without reverting. Re-reads the
    target's status so a run that raced to ``success`` past the gate is never reverted."""
    target_run_id = job.execution.rollback_target_run_id
    if target_run_id is None:
        return None
    if await get_run_status(target_run_id) == "success":
        logger.info(
            "Rollback skipped: target run completed successfully",
            run_id=job.identity.run_id,
            target_run_id=target_run_id,
        )
        return None
    return await _resolve_rollback_base(graph, job.identity.thread_id, job.user, target_run_id)


async def _has_own_checkpoints(graph: Any, job: RunJob) -> bool:
    """Whether this run already wrote checkpoints on its thread, i.e. it is being retried."""
    history_config = create_thread_config(job.identity.thread_id, job.user)
    history_config.setdefault("configurable", {})["checkpoint_ns"] = ""
    async for _checkpoint in graph.checkpointer.alist(history_config, filter={"run_id": job.identity.run_id}, limit=1):
        return True
    return False


async def _resolve_rollback_base(graph: Any, thread_id: str, user: User, target_run_id: str) -> str | None:
    """Fork base = ``parent_config`` of the target run's oldest checkpoint. Every checkpoint carries
    its run_id in metadata, so the checkpointer filter yields exactly that run's rows, newest first."""
    history_config = create_thread_config(thread_id, user)
    history_config.setdefault("configurable", {})["checkpoint_ns"] = ""
    oldest_target = None
    async for checkpoint in graph.checkpointer.alist(history_config, filter={"run_id": target_run_id}):
        oldest_target = checkpoint
    if oldest_target is None:
        return None
    parent = oldest_target.parent_config or {}
    return (parent.get("configurable") or {}).get("checkpoint_id")


def _resolve_input(job: RunJob) -> Any:
    """Return graph input — either raw data or a LangGraph Command."""
    if job.execution.command is not None:
        return map_command_to_langgraph(job.execution.command)
    return job.execution.input_data


def _resolve_stream_modes(stream_mode: str | list[str] | None) -> list[str]:
    """Normalize stream_mode to a list."""
    if stream_mode is None:
        return _DEFAULT_STREAM_MODES.copy()
    if isinstance(stream_mode, str):
        return [stream_mode]
    return list(stream_mode)


# ------------------------------------------------------------------
# End event (tells SSE consumers the stream is finished)
# ------------------------------------------------------------------


async def _signal_end_event(run_id: str, status: str) -> None:
    """Publish an 'end' event to the broker so SSE consumers close cleanly.

    Without this, the SSE connection hangs after the last data event
    because the broker never signals completion on success/interrupt.
    Error and cancel paths already send end events via signal_run_error
    and signal_run_cancelled respectively.
    """
    broker = broker_manager.get_broker(run_id)
    if broker is None or broker.is_finished():
        return

    event_id = await broker_manager.allocate_event_id(run_id)
    await broker.put(event_id, ("end", {"status": status}))


# ------------------------------------------------------------------
# Done signal (Redis key for fast completion polling)
# ------------------------------------------------------------------

_DONE_KEY_TTL_SECONDS = 3600


async def _signal_run_done(run_id: str) -> None:
    """Set a Redis key indicating the run has finished.

    WorkerExecutor.wait_for_completion polls this key instead of
    subscribing to the broker's event channel. Simpler, no subscription
    race, no message parsing. Falls back silently if Redis unavailable.
    """
    try:
        client = redis_manager.get_client()
        done_key = f"{settings.redis.REDIS_CHANNEL_PREFIX}done:{run_id}"
        await client.set(done_key, "1", ex=_DONE_KEY_TTL_SECONDS)
    except Exception:
        logger.debug("Redis done-key set failed (non-critical)", run_id=run_id)
