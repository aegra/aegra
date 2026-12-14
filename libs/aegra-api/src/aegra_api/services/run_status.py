"""Run and thread status management.

Provides the database-level status update operations used by both the
API layer (cancel, interrupt) and the execution layer (run_executor,
worker_executor). Extracted from api/runs.py to eliminate the circular
dependency where service code imported from the API module.
"""

import asyncio
from collections.abc import Collection
from datetime import UTC, datetime
from typing import Any, cast

import structlog
from sqlalchemy import CTE, ColumnElement, CursorResult, and_, exists, or_, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from aegra_api.core.active_runs import RunAttempt, finish_before_cancel
from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.core.orm import _get_session_maker
from aegra_api.core.serializers import GeneralSerializer
from aegra_api.models.run_job import RunJob
from aegra_api.services.run_completion import notify_run_completed
from aegra_api.services.thread_state_service import ThreadValues
from aegra_api.services.webhook_delivery import RunOutcome, job_for_run, report_run
from aegra_api.utils.status_compat import validate_run_status, validate_thread_status

logger = structlog.getLogger(__name__)
_serializer = GeneralSerializer()
ACTIVE_RUN_STATES = ("pending", "running")


def _active_claim(attempt: RunAttempt | None) -> ColumnElement[bool]:
    if attempt is None:
        return RunORM.status.in_(ACTIVE_RUN_STATES)
    return and_(
        RunORM.run_id == attempt.run_id,
        RunORM.status == "running",
        RunORM.claimed_by == attempt.claim_id,
    )


def _displaced_claim(run_id: str, user_id: str) -> CTE:
    # RETURNING shows the cleared claim; locking the row first reads the claim this update displaces.
    return (
        select(RunORM.run_id, RunORM.claimed_by)
        .where(RunORM.run_id == run_id, RunORM.user_id == user_id)
        .with_for_update()
        .cte("displaced")
    )


async def start_run(run_id: str, *, user_id: str, attempt: RunAttempt | None = None) -> bool:
    """Move an active run to running without reviving a terminal run."""
    if attempt is not None and (attempt.lost or attempt.draining):
        return False
    maker = _get_session_maker()
    async with maker() as session:
        result = await session.execute(
            update(RunORM)
            .where(
                RunORM.run_id == run_id,
                RunORM.user_id == user_id,
                _active_claim(attempt),
            )
            .values(status="running", updated_at=datetime.now(UTC))
            .returning(RunORM.run_id)
        )
        started = result.scalar_one_or_none() is not None
        if started:
            await session.commit()
        else:
            await session.rollback()
            if attempt is not None:
                attempt.lose_claim()
        return started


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
) -> None:
    """Update threads that no longer have a pending or running run.

    Does not commit so callers can keep the run and thread transitions in
    one transaction.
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
    await session.execute(
        update(ThreadORM)
        .where(
            ThreadORM.thread_id.in_(thread_ids),
            ThreadORM.user_id == user_id,
            ~active_run_exists,
        )
        .values(status=validated, updated_at=datetime.now(UTC))
    )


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
    """
    now = datetime.now(UTC)
    displaced = _displaced_claim(run_id, user_id)
    result = cast(
        CursorResult,
        await session.execute(
            update(RunORM)
            .where(
                RunORM.run_id == displaced.c.run_id,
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
            .returning(RunORM.run_id, displaced.c.claimed_by)
        ),
    )
    row = result.one_or_none()
    if row is None:
        return False

    await set_thread_status_if_no_active_runs(session, [thread_id], "idle", user_id=user_id)
    await session.commit()
    report_run(webhook_job, RunOutcome(status="interrupted"), run_id=run_id, claim_id=row.claimed_by)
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
    attempt: RunAttempt | None = None,
) -> bool:
    """Conditionally update run and thread status in one transaction, then report the run.

    Returns false when another actor has already made the run terminal. This
    prevents an expired worker from overwriting a reconciled cancellation, and
    leaves the run's webhook to that actor, so every run is reported once.
    ``thread_values`` refreshes the thread cache in the same transaction.
    """
    if attempt is not None and (attempt.lost or attempt.draining):
        return False
    validated_run = validate_run_status(status)
    validated_thread = validate_thread_status(thread_status)
    maker = _get_session_maker()

    run_values: dict[str, Any] = {
        "status": validated_run,
        "claimed_by": None,
        "lease_expires_at": None,
        "updated_at": datetime.now(UTC),
    }
    if output is not None:
        run_values["output"] = _safe_serialize(output, run_id)
    if error is not None:
        run_values["error_message"] = error

    async with maker() as session:
        displaced = _displaced_claim(run_id, user_id)
        result = await session.execute(
            update(RunORM)
            .where(
                RunORM.run_id == displaced.c.run_id,
                RunORM.user_id == user_id,
                RunORM.thread_id == thread_id,
                _active_claim(attempt),
            )
            .values(**run_values)
            .returning(RunORM.run_id, displaced.c.claimed_by)
        )
        row = result.one_or_none()
        if row is None:
            await session.rollback()
            if attempt is not None:
                attempt.lose_claim()
            logger.info("Skipped finalizing terminal or reassigned run", run_id=run_id, status=validated_run)
            return False

        if thread_values is not None:
            await _set_thread_values_in_savepoint(session, thread_id, thread_values, user_id=user_id, run_id=run_id)
        await set_thread_status_if_no_active_runs(
            session,
            [thread_id],
            validated_thread,
            user_id=user_id,
        )
        if attempt is None:
            await session.commit()
        else:
            # A heartbeat can observe our own terminal UPDATE before we receive COMMIT's reply.
            await finish_before_cancel(asyncio.create_task(session.commit()))
            attempt.completed = True
        webhook_error = {"error": error_type, "message": error} if error is not None else None
        outcome = RunOutcome(status=validated_run, error=webhook_error)
        report_run(webhook_job, outcome, run_id=run_id, claim_id=row.claimed_by)

    logger.info("Finalized run", run_id=run_id, status=validated_run, thread_status=validated_thread)
    return True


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
    if await finalize_run(
        run.run_id,
        run.thread_id,
        user_id=run.user_id,
        status="interrupted",
        thread_status="idle",
        output={},
        webhook_job=job_for_run(run),
    ):
        await notify_run_completed(run.run_id, "interrupted")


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
