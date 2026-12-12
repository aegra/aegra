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

from aegra_api.core.active_runs import RunAttempt, active_runs, executing_runs
from aegra_api.core.auth_ctx import with_auth_ctx
from aegra_api.models.run_job import RunJob
from aegra_api.observability.otel import flush_otel_spans
from aegra_api.services.broker import broker_manager
from aegra_api.services.event_streaming.native_stream import stream_native_v3_events
from aegra_api.services.graph_streaming import stream_graph_events
from aegra_api.services.langgraph_service import create_run_config, create_thread_config, get_langgraph_service
from aegra_api.services.run_completion import notify_run_completed
from aegra_api.services.run_status import finalize_run, start_run
from aegra_api.services.streaming_service import streaming_service
from aegra_api.services.thread_state_service import ThreadStateService, ThreadValues
from aegra_api.services.webhook_delivery import finish_executing
from aegra_api.utils.run_utils import map_command_to_langgraph

logger = structlog.getLogger(__name__)

_thread_state_service = ThreadStateService()

_DEFAULT_STREAM_MODES = ["values"]

_TIMEOUT_ERROR = "Job exceeded maximum execution time"


async def execute_run(job: RunJob, *, attempt: RunAttempt | None = None) -> None:
    """Execute a graph run, stream events to the broker, and update DB.

    Handles the full lifecycle: status transitions, event streaming,
    interrupt detection, cancellation, and error signaling.
    """
    run_id = job.identity.run_id
    thread_id = job.identity.thread_id
    user_id = job.user.identity
    finalized = False
    status = "interrupted"
    error_type: str | None = None
    # What the completion webhook reports; partial values survive a failed run.
    result = _GraphResult()
    started_at: datetime | None = None
    executing_runs.add(attempt.claim_id if attempt else run_id)

    try:
        if not await start_run(run_id, user_id=user_id, attempt=attempt):
            logger.info("Run became terminal before execution started", run_id=run_id)
            return
        started_at = datetime.now(UTC)

        final_output = await _stream_graph(job, result, attempt=attempt)

        status = "interrupted" if final_output.has_interrupt else "success"
        finalized = await finalize_run(
            run_id,
            thread_id,
            user_id=user_id,
            status=status,
            thread_status="interrupted" if final_output.has_interrupt else "idle",
            output=final_output.data,
            webhook_job=job,
            thread_values=result.thread_values,
            attempt=attempt,
        )
    except asyncio.CancelledError:
        if attempt and (attempt.lost or attempt.draining):
            logger.info("Attempt stopped for handoff", run_id=run_id)
            raise
        status = "interrupted"
        if attempt and attempt.timed_out:
            status, error_type = "error", "TimeoutError"
            finalized = await finalize_run(
                run_id,
                thread_id,
                user_id=user_id,
                status="error",
                thread_status="error",
                output={},
                error=_TIMEOUT_ERROR,
                error_type="TimeoutError",
                webhook_job=job,
                thread_values=result.thread_values,
                attempt=attempt,
            )
        else:
            finalized = await finalize_run(
                run_id,
                thread_id,
                user_id=user_id,
                status="interrupted",
                thread_status="idle",
                output={},
                webhook_job=job,
                thread_values=result.thread_values,
                attempt=attempt,
            )
        raise
    except Exception as exc:
        if attempt and (attempt.lost or attempt.draining):
            logger.info("Lost attempt stopped with a graph error", run_id=run_id)
            return
        logger.exception("Run failed", run_id=run_id)
        status, error_type = "error", type(exc).__name__
        finalized = await finalize_run(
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
            attempt=attempt,
        )
    finally:
        if active_runs.get(run_id) is asyncio.current_task():
            active_runs.pop(run_id)
        finish_executing(job, values=result.state, run_started_at=started_at, attempt=attempt)
        if finalized:
            await notify_run_completed(run_id, status, error_type=error_type)
            await _best_effort_flush(run_id)


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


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


async def _stream_graph(
    job: RunJob, result: _GraphResult | None = None, *, attempt: RunAttempt | None = None
) -> _GraphResult:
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
            attempt=attempt,
            access_context="threads.create_run",
            user=job.user,
            context=job.execution.context,
        ) as graph,
        with_auth_ctx(job.user, job.user.permissions),  # type: ignore[arg-type]
    ):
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
