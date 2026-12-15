"""Run and thread status management.

Provides the database-level status update operations used by both the
API layer (cancel, interrupt) and the execution layer (run_executor,
worker_executor). Extracted from api/runs.py to eliminate the circular
dependency where service code imported from the API module.
"""

from collections.abc import Collection, Iterable
from datetime import UTC, datetime, timedelta
from typing import Any, NamedTuple, cast

import structlog
from redis import RedisError
from sqlalchemy import TIMESTAMP, ColumnElement, CursorResult, Select, exists, or_, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from aegra_api.core.active_runs import active_runs
from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.core.orm import _get_session_maker
from aegra_api.core.serializers import GeneralSerializer
from aegra_api.models.run_job import RunJob
from aegra_api.services.streaming_service import streaming_service
from aegra_api.services.thread_state_service import ThreadValues
from aegra_api.services.webhook_delivery import (
    RunOutcome,
    job_for_run,
    job_for_webhook,
    report_run,
    stop_waiting_for_executor,
)
from aegra_api.settings import settings
from aegra_api.utils.status_compat import validate_run_status, validate_thread_status

logger = structlog.getLogger(__name__)
_serializer = GeneralSerializer()
# A run in one of these states occupies its thread: it has (or is about to get) a task.
ACTIVE_RUN_STATES = ("pending", "running")
# Internal double-texting park state: the run waits behind an active run and has no
# task or worker. Reported as ``pending`` over the API (Run.validate_status).
QUEUED_RUN_STATE = "queued"
# A run that has not ended: occupying its thread, or parked behind the run that does.
OPEN_RUN_STATES = (*ACTIVE_RUN_STATES, QUEUED_RUN_STATE)
# Strategies whose run, when parked, waits for the run it pre-empted rather than queueing.
PREEMPTING_STRATEGIES = ("interrupt", "rollback")
# Stamped into execution_params when a multitask gate pre-empts a live run, so the heartbeat,
# the reaper and the drain path end it as ``interrupted`` even if the pub/sub cancel was lost.
INTERRUPT_REQUESTED_KEY = "_interrupt_requested_at"


def interrupt_requested_expr() -> ColumnElement[str]:
    """The pre-emption stamp as SQL text (``->>``); NULL for a run that was never pre-empted."""
    return RunORM.execution_params[INTERRUPT_REQUESTED_KEY].astext


def mark_interrupt_requested(run: RunORM, *, now: datetime) -> None:
    """Record the pre-emption on the row (a fresh dict, so the JSONB change is detected). The first
    stamp stays: a repeated double-text must not restart the pre-emption timeout."""
    params = run.execution_params or {}
    if INTERRUPT_REQUESTED_KEY in params:
        return
    run.execution_params = {**params, INTERRUPT_REQUESTED_KEY: now.isoformat()}


def interrupt_requested(execution_params: dict[str, Any] | None) -> bool:
    return bool((execution_params or {}).get(INTERRUPT_REQUESTED_KEY))


# Ending a run. Its own executor ends it with ``finalize_run``. Anyone else (the API, the admission
# gate, the reaper, the drain, the recovery sweeps) ends it with a guarded write (``end_runs``, or the
# gate's locked rows), commits, then hands the result to ``settle_ended_runs``. Only a run that held
# its thread frees it, so only those paths lead to ``dispatch_next_queued_run``: ``finalize_run``
# itself, the API after ending a run nothing can still execute, and the recovery sweeps' scan of
# stranded queues (``BaseExecutor.recover_stranded_queues``).


class EndedRun(NamedTuple):
    """A run someone other than its executor just made terminal, with the job its webhook needs."""

    run_id: str
    thread_id: str
    user_id: str
    job: RunJob | None


# RETURNING columns for a bulk terminal UPDATE: enough to settle the thread and rebuild the webhook job.
_ENDED_RUN_COLUMNS = (
    RunORM.run_id,
    RunORM.thread_id,
    RunORM.user_id,
    RunORM.execution_params,
    RunORM.assistant_id,
    RunORM.created_at,
)


def ended_run_of(run: RunORM) -> EndedRun:
    """An ``EndedRun`` for a row the caller holds, read before its terminal write is committed."""
    return EndedRun(run.run_id, run.thread_id, run.user_id, job_for_run(run))


async def end_runs(session: AsyncSession, outcome: RunOutcome, *where: ColumnElement[bool]) -> list[EndedRun]:
    """End the open runs matching ``where`` with ``outcome`` and drop any worker claim, in one guarded
    UPDATE: a run someone else ended first is not matched, so each run is ended once. Does not commit."""
    values: dict[str, Any] = {
        "status": validate_run_status(outcome.status),
        "claimed_by": None,
        "lease_expires_at": None,
        "updated_at": datetime.now(UTC),
    }
    if outcome.error is not None:
        values["error_message"] = outcome.error.get("message")
    result = await session.execute(
        update(RunORM).where(RunORM.status.in_(OPEN_RUN_STATES), *where).values(**values).returning(*_ENDED_RUN_COLUMNS)
    )
    ended = []
    for run_id, thread_id, user_id, params, assistant_id, created_at in result.all():
        job = job_for_webhook(
            params, run_id=run_id, thread_id=thread_id, assistant_id=assistant_id, created_at=created_at
        )
        ended.append(EndedRun(run_id, thread_id, user_id, job))
    return ended


async def end_preempted_runs(session: AsyncSession, *where: ColumnElement[bool]) -> list[EndedRun]:
    """``end_runs`` as ``interrupted`` for the pre-empted (stamped) runs matching ``where``."""
    return await end_runs(session, RunOutcome(status="interrupted"), interrupt_requested_expr().isnot(None), *where)


def report_ended(ended: Iterable[EndedRun], outcome: RunOutcome) -> None:
    """Report runs whose terminal status the caller has just committed; that guarded update was the
    only one to win for each run, so this is its only report (a run executing here is sent by its executor)."""
    for run in ended:
        if run.job is not None:  # no webhook asked for, nothing to send (as the reaper does on main)
            report_run(run.job, outcome, run_id=run.run_id)


async def settle_ended_runs(
    session: AsyncSession, ended: list[EndedRun], outcome: RunOutcome, *, thread_status: str | None
) -> None:
    """The second half of ending runs outside their executor, after the commit that ended them: report
    each run, then set its thread to ``thread_status`` where nothing is active any more. ``None`` for runs
    dropped from the queue, which never held their thread.

    The thread write is a transaction of its own, taken after the run rows were released: the gate and
    ``finalize_run`` lock thread-then-run, so holding a run lock while locking threads could deadlock.
    """
    report_ended(ended, outcome)
    if not ended or thread_status is None:
        return
    # One sorted batch, so two sweeps settling overlapping threads cannot deadlock on each other.
    thread_ids = sorted({run.thread_id for run in ended})
    await session.execute(
        select(ThreadORM.thread_id)
        .where(ThreadORM.thread_id.in_(thread_ids))
        .order_by(ThreadORM.thread_id)
        .with_for_update()
    )
    threads_by_user: dict[str, set[str]] = {}
    for run in ended:
        threads_by_user.setdefault(run.user_id, set()).add(run.thread_id)
    for user_id, user_thread_ids in threads_by_user.items():
        # Only a thread still ``busy`` from the ended run: a newer run may have finished or paused it
        # since the run rows committed, and that later status must not be overwritten.
        await set_thread_status_if_no_active_runs(
            session, user_thread_ids, thread_status, user_id=user_id, only_if_status="busy"
        )
    await session.commit()


async def finalize_overdue_preemptions(session: AsyncSession) -> list[str]:
    """End pre-empted runs still ``running`` past MULTITASK_PREEMPT_TIMEOUT_SECONDS as ``interrupted``,
    so a task that ignores cancellation cannot hold its thread forever. Returns their run ids."""
    cutoff = datetime.now(UTC) - timedelta(seconds=settings.multitask.MULTITASK_PREEMPT_TIMEOUT_SECONDS)
    ended = await end_preempted_runs(
        session,
        RunORM.status == "running",
        interrupt_requested_expr().cast(TIMESTAMP(timezone=True)) < cutoff,
    )
    if not ended:
        return []
    await session.commit()
    for run in ended:
        # The task may never exit, so its report must not wait for it; its own finalize now loses the CAS.
        stop_waiting_for_executor(run.run_id)
    await settle_ended_runs(session, ended, RunOutcome(status="interrupted"), thread_status="idle")
    logger.warning("Pre-empted runs ignored cancellation past the timeout", run_ids=[run.run_id for run in ended])
    return [run.run_id for run in ended]


async def drop_queued_runs(
    session: AsyncSession, thread_id: str, *, user_id: str, run_id: str | None = None
) -> list[str]:
    """End the thread's parked runs (or just ``run_id``) as ``interrupted``, commit, report them and
    close their streams. The thread is left alone: a parked run never held it. Returns the dropped ids;
    empty when there were none (or ``run_id`` was promoted meanwhile and must be cancelled as active)."""
    where = [RunORM.status == QUEUED_RUN_STATE, RunORM.thread_id == thread_id, RunORM.user_id == user_id]
    if run_id is not None:
        where.append(RunORM.run_id == run_id)
    dropped = await end_runs(session, RunOutcome(status="interrupted"), *where)
    if not dropped:
        return []
    await session.commit()
    await settle_ended_runs(session, dropped, RunOutcome(status="interrupted"), thread_status=None)
    logger.info("Dropped queued runs", thread_id=thread_id, run_ids=[run.run_id for run in dropped])
    for run in dropped:
        # Nothing will execute the run, so nobody else ends a stream a client may hold on it.
        try:
            await streaming_service.signal_run_cancelled(run.run_id)
        except (RedisError, OSError):
            logger.exception("Failed to close a dropped run's stream", run_id=run.run_id)
    return [run.run_id for run in dropped]


async def active_runs_after_dropping_queue(session: AsyncSession, thread_id: str, *, user_id: str) -> list[RunORM]:
    """For a thread about to be deleted: drop its parked runs, then return its active runs to cancel.
    Parked runs go first, or the active run's finalize would promote one onto the thread being deleted."""

    def runs_in(states: tuple[str, ...]) -> Select[tuple[RunORM]]:
        return select(RunORM).where(RunORM.thread_id == thread_id, RunORM.user_id == user_id, RunORM.status.in_(states))

    runs = list((await session.scalars(runs_in(OPEN_RUN_STATES))).all())
    if any(run.status == QUEUED_RUN_STATE for run in runs):
        await drop_queued_runs(session, thread_id, user_id=user_id)
        # Re-read: a parked run promoted meanwhile is active now and must be cancelled too.
        runs = list((await session.scalars(runs_in(ACTIVE_RUN_STATES))).all())
    return runs


def stranded_queues_stmt() -> Select[tuple[str]]:
    """Threads holding a parked run while no run occupies them: a lost dispatch, for a recovery sweep
    to promote. Under the ``reject`` policy a thread paused on a human-in-the-loop interrupt is left
    out (promotion is refused there) unless a pre-emption's replacement is parked on it."""
    occupying = aliased(RunORM)
    stmt = (
        select(RunORM.thread_id)
        .where(
            RunORM.status == QUEUED_RUN_STATE,
            ~exists().where(occupying.thread_id == RunORM.thread_id, occupying.status.in_(ACTIVE_RUN_STATES)),
        )
        .distinct()
    )
    if settings.multitask.MULTITASK_PAUSED_THREAD_POLICY == "reject":
        stmt = stmt.join(ThreadORM, ThreadORM.thread_id == RunORM.thread_id).where(
            or_(ThreadORM.status != "interrupted", multitask_strategy_expr().in_(PREEMPTING_STRATEGIES))
        )
    return stmt


def multitask_strategy_expr() -> ColumnElement[str]:
    """The strategy a run was created with, as stored in execution_params (NULL on old rows)."""
    return RunORM.execution_params[("behavior", "multitask_strategy")].astext


def may_still_execute(run: RunORM) -> bool:
    """Whether a task may still be executing ``run``: a local task in this process, or a worker claim.
    An expired lease does not prove its worker stopped (it may only be late), so the claim counts."""
    return active_runs.get(run.run_id) is not None or run.claimed_by is not None


async def start_run(run_id: str, *, user_id: str) -> bool:
    """Move an active run to running via CAS, so a run cancelled or pre-empted between dispatch
    and start cannot resurrect itself (a pre-empted one stays active for its executor to end)."""
    maker = _get_session_maker()
    async with maker() as session:
        result = await session.execute(
            update(RunORM)
            .where(
                RunORM.run_id == run_id,
                RunORM.user_id == user_id,
                RunORM.status.in_(ACTIVE_RUN_STATES),
                interrupt_requested_expr().is_(None),
            )
            .values(status="running", updated_at=datetime.now(UTC))
            .returning(RunORM.run_id)
        )
        started = result.scalar_one_or_none() is not None
        if started:
            await session.commit()
        else:
            await session.rollback()
        return started


async def get_run_status(run_id: str) -> str | None:
    """Return a run's current status, or None if the run no longer exists."""
    maker = _get_session_maker()
    async with maker() as session:
        return await session.scalar(select(RunORM.status).where(RunORM.run_id == run_id))


async def is_run_finished(run_id: str) -> bool:
    """True once the run has ended (or no longer exists)."""
    status = await get_run_status(run_id)
    return status is None or status not in OPEN_RUN_STATES


async def set_thread_status(session: AsyncSession, thread_id: str, status: str) -> None:
    """Update a thread's status column.

    Does NOT commit — the caller controls the transaction boundary.
    This allows thread status and run updates to share a single commit.
    """
    validated = validate_thread_status(status)
    result = cast(
        CursorResult,
        await session.execute(
            update(ThreadORM)
            .where(ThreadORM.thread_id == thread_id)
            .values(status=validated, updated_at=datetime.now(UTC))
        ),
    )
    if result.rowcount == 0:
        raise ValueError(f"Thread '{thread_id}' not found")


async def set_thread_values(
    session: AsyncSession,
    thread_id: str,
    thread_values: ThreadValues,
    *,
    user_id: str,
) -> None:
    """Cache the latest checkpoint's values and interrupts on the thread row. Does not commit."""
    cached = ThreadORM.values_checkpoint_id
    # Checkpoint ids sort by creation time, so an older snapshot never replaces a newer one.
    not_older = (
        cached.is_(None)
        if thread_values.checkpoint_id is None
        else or_(cached.is_(None), cached <= thread_values.checkpoint_id)
    )
    await session.execute(
        update(ThreadORM)
        .where(ThreadORM.thread_id == thread_id, ThreadORM.user_id == user_id, not_older)
        .values(
            values_json=thread_values.values,
            interrupts_json=thread_values.interrupts,
            values_checkpoint_id=thread_values.checkpoint_id,
        )
    )


async def store_thread_values(thread_id: str, thread_values: ThreadValues, *, user_id: str) -> None:
    """Commit the thread cache in its own transaction; a failed write leaves the old cache in place."""
    maker = _get_session_maker()
    async with maker() as session:
        try:
            await set_thread_values(session, thread_id, thread_values, user_id=user_id)
            await session.commit()
        except SQLAlchemyError as exc:
            await session.rollback()
            logger.warning("Could not cache thread values", thread_id=thread_id, error=type(exc).__name__)


async def set_thread_status_if_no_active_runs(
    session: AsyncSession,
    thread_ids: Collection[str],
    status: str,
    *,
    user_id: str,
    only_if_status: str | None = None,
) -> None:
    """Update threads that no longer have a pending or running run.

    Does not commit so callers can keep the run and thread transitions in
    one transaction. Queued runs hold no task, so they do not count. With
    ``only_if_status``, a thread whose status has moved on since is left alone.
    """
    if not thread_ids:
        return

    validated = validate_thread_status(status)
    active_run_exists = exists(
        select(RunORM.run_id)
        .where(
            RunORM.thread_id == ThreadORM.thread_id,
            RunORM.user_id == user_id,
            RunORM.status.in_(ACTIVE_RUN_STATES),
        )
        .correlate(ThreadORM)
    )
    conditions = [ThreadORM.thread_id.in_(thread_ids), ThreadORM.user_id == user_id, ~active_run_exists]
    if only_if_status is not None:
        conditions.append(ThreadORM.status == validate_thread_status(only_if_status))
    await session.execute(update(ThreadORM).where(*conditions).values(status=validated, updated_at=datetime.now(UTC)))


async def _lock_thread_row(session: AsyncSession, thread_id: str) -> None:
    """Take the thread row lock before any run row, matching the admission gate; the reverse
    order deadlocks (40P01) against a concurrent interrupt/rollback create."""
    await session.execute(select(ThreadORM.thread_id).where(ThreadORM.thread_id == thread_id).with_for_update())


async def interrupt_unowned_run(
    session: AsyncSession,
    run_id: str,
    thread_id: str,
    *,
    user_id: str,
    webhook_job: RunJob | None,
) -> bool:
    """Interrupt an active run only when it has no live database owner, and report it.

    The ownership predicate is checked in the UPDATE so a worker that renews
    or claims the run concurrently cannot be overwritten by the API process.
    If a live worker merely missed its lease, the caller asks it to stop through
    the broker, and guarded finalization rejects any late worker write.
    Does not dispatch queued runs: only the caller knows whether a task still executes this one.
    """
    now = datetime.now(UTC)
    # Lock-then-CAS in a SAVEPOINT: on a miss, rolling it back releases the thread lock at once
    # (the owner's finalize needs it) without expiring rows a bulk cancel is still iterating.
    savepoint = await session.begin_nested()
    await _lock_thread_row(session, thread_id)
    result = cast(
        CursorResult,
        await session.execute(
            update(RunORM)
            .where(
                RunORM.run_id == run_id,
                RunORM.thread_id == thread_id,
                RunORM.user_id == user_id,
                RunORM.status.in_(ACTIVE_RUN_STATES),
                or_(
                    RunORM.claimed_by.is_(None),
                    RunORM.lease_expires_at < now,
                ),
            )
            .values(
                status="interrupted",
                claimed_by=None,
                lease_expires_at=None,
                updated_at=now,
            )
            .returning(RunORM.run_id)
        ),
    )
    if result.scalar_one_or_none() is None:
        await savepoint.rollback()
        return False
    await savepoint.commit()

    await set_thread_status_if_no_active_runs(session, [thread_id], "idle", user_id=user_id)
    await session.commit()
    report_run(webhook_job, RunOutcome(status="interrupted"), run_id=run_id)
    logger.info("Interrupted unowned run", run_id=run_id, thread_id=thread_id)
    return True


async def finalize_run(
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
) -> bool:
    """Conditionally update run and thread status in one transaction, then report the run.

    Returns false when another actor has already made the run terminal (a reconciled
    cancellation or a multitask pre-emption) and leaves the run's webhook to that actor, so
    every run is reported once. Dispatches the next queued run either way.
    ``thread_values`` refreshes the thread cache in the same transaction.
    """
    validated_run = validate_run_status(status)
    validated_thread = validate_thread_status(thread_status)
    maker = _get_session_maker()

    run_values: dict[str, Any] = {
        "status": validated_run,
        "updated_at": datetime.now(UTC),
    }
    if output is not None:
        run_values["output"] = _safe_serialize(output, run_id)
    if error is not None:
        run_values["error_message"] = error

    async with maker() as session:
        await _lock_thread_row(session, thread_id)
        result = await session.execute(
            update(RunORM)
            .where(
                RunORM.run_id == run_id,
                RunORM.user_id == user_id,
                RunORM.status.in_(ACTIVE_RUN_STATES),
            )
            .values(**run_values)
            .returning(RunORM.run_id)
        )
        if result.scalar_one_or_none() is None:
            await session.rollback()
            logger.info("Skipped finalizing terminal run", run_id=run_id, status=validated_run)
            finalized = False
        else:
            if thread_values is not None:
                await _set_thread_values_in_savepoint(session, thread_id, thread_values, user_id=user_id, run_id=run_id)
            await set_thread_status_if_no_active_runs(
                session,
                [thread_id],
                validated_thread,
                user_id=user_id,
            )
            await session.commit()
            finalized = True
            webhook_error = {"error": error_type, "message": error} if error is not None else None
            report_run(webhook_job, RunOutcome(status=validated_run, error=webhook_error), run_id=run_id)

    if finalized:
        logger.info("Finalized run", run_id=run_id, status=validated_run, thread_status=validated_thread)
    await dispatch_next_queued_run(thread_id)
    return finalized


async def dispatch_next_queued_run(thread_id: str) -> None:
    """Best-effort promotion of the oldest queued run; idempotent while the thread is occupied or
    paused. Failures are logged, not raised: recovery sweeps re-dispatch stranded queues."""
    # Deferred: executor -> run_executor -> run_status would cycle at module load.
    from aegra_api.services.executor import executor

    try:
        await executor.dispatch_next_for_thread(thread_id)
    except Exception:  # intentionally broad — ANY failure here must not clobber the committed status
        logger.exception("Failed to dispatch next queued run", thread_id=thread_id)


async def _set_thread_values_in_savepoint(
    session: AsyncSession,
    thread_id: str,
    thread_values: ThreadValues,
    *,
    user_id: str,
    run_id: str,
) -> None:
    # A rejected cache write must not roll back the run's terminal status.
    try:
        async with session.begin_nested():
            await set_thread_values(session, thread_id, thread_values, user_id=user_id)
    except SQLAlchemyError as exc:
        logger.warning("Could not cache thread values", run_id=run_id, thread_id=thread_id, error=type(exc).__name__)


async def interrupt_run_before_delete(run: RunORM) -> None:
    """Commit the cancel of an active run whose row is about to be deleted, so it is still reported.

    A worker in another process would find the row gone and could neither finalize nor report the run.
    """
    await finalize_run(
        run.run_id,
        run.thread_id,
        user_id=run.user_id,
        status="interrupted",
        thread_status="idle",
        output={},
        webhook_job=job_for_run(run),
    )


def _safe_serialize(output: Any, run_id: str) -> Any:
    """Serialize output with a fallback for non-JSON-compatible objects."""
    try:
        return _serializer.serialize(output)
    except Exception as exc:
        logger.warning("Output serialization failed", run_id=run_id, error=str(exc))
        return {
            "error": "Output serialization failed",
            "original_type": str(type(output)),
        }
