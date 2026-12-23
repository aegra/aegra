"""Abstract interface for run execution dispatch.

Follows the same strategy pattern as the broker abstraction:
one interface, two backends (local asyncio tasks vs Redis workers).
"""

import asyncio
from abc import ABC, abstractmethod
from datetime import UTC, datetime

import structlog
from redis import RedisError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.core.orm import _get_session_maker
from aegra_api.models.run_job import RunJob
from aegra_api.services.run_status import (
    ACTIVE_RUN_STATES,
    QUEUED_RUN_STATE,
    end_runs,
    may_start_on_thread,
    report_ended,
    set_thread_status,
    stranded_queues_stmt,
)
from aegra_api.services.streaming_service import streaming_service
from aegra_api.services.webhook_delivery import RunOutcome

logger = structlog.getLogger(__name__)


class BaseExecutor(ABC):
    """Dispatches RunJobs for execution and tracks their lifecycle."""

    # Cleared by _begin_shutdown() so a finalize during shutdown does not promote a queued
    # run the exiting process would orphan; recovery (startup sweep / reaper) picks it up.
    _accepting: bool = True
    # Dispatches past the _accepting check; _begin_shutdown() waits for them so a
    # promotion cannot commit queued->pending and submit() behind the drain.
    _inflight_dispatches: int = 0
    _dispatches_idle: asyncio.Event | None = None

    @abstractmethod
    async def submit(self, job: RunJob) -> None:
        """Enqueue a job for execution. Returns immediately."""

    @abstractmethod
    async def wait_for_completion(self, run_id: str, *, timeout: float = 300.0) -> None:
        """Block until the run reaches a terminal state.

        Raises:
            TimeoutError: The run was still running after *timeout* seconds.
        """

    @abstractmethod
    async def start(self) -> None:
        """Initialize resources (called during app startup)."""

    @abstractmethod
    async def stop(self) -> None:
        """Drain in-flight work and release resources (called during shutdown)."""

    async def _begin_shutdown(self) -> None:
        """Stop accepting queued-run dispatches and wait for in-flight ones; first step of ``stop()``.
        A dispatch counts itself in synchronously after the ``_accepting`` check, so none slips past."""
        self._accepting = False
        while self._inflight_dispatches > 0:
            if self._dispatches_idle is None:
                self._dispatches_idle = asyncio.Event()
            self._dispatches_idle.clear()
            await self._dispatches_idle.wait()

    async def dispatch_next_for_thread(self, thread_id: str) -> None:
        """Promote and submit the oldest queued run on a thread under the thread row lock;
        a no-op while a run occupies the thread or a human-in-the-loop pause holds it."""
        if not self._accepting:
            return
        self._inflight_dispatches += 1
        try:
            await self._dispatch_next_for_thread(thread_id)
        finally:
            self._inflight_dispatches -= 1
            if self._inflight_dispatches == 0 and self._dispatches_idle is not None:
                self._dispatches_idle.set()

    async def _dispatch_next_for_thread(self, thread_id: str) -> None:
        maker = _get_session_maker()
        while True:
            async with maker() as session:
                thread = await session.scalar(
                    select(ThreadORM).where(ThreadORM.thread_id == thread_id).with_for_update()
                )
                if thread is None:
                    return  # deleted underneath us; its runs cascade with it
                occupied = await session.scalar(
                    select(RunORM.run_id)
                    .where(RunORM.thread_id == thread_id, RunORM.status.in_(ACTIVE_RUN_STATES))
                    .limit(1)
                )
                if occupied is not None:
                    return
                run_orm = await session.scalar(
                    select(RunORM)
                    .where(RunORM.thread_id == thread_id, RunORM.status == QUEUED_RUN_STATE)
                    .order_by(RunORM.created_at.asc())
                    .limit(1)
                    .with_for_update(skip_locked=True)
                )
                if run_orm is None:
                    return
                if not may_start_on_thread(thread.status, run_orm.execution_params):
                    return
                try:
                    job = RunJob.from_run_orm(run_orm)
                except (ValueError, KeyError, TypeError) as exc:
                    # A corrupt/legacy row can never run: end it so the sweeps stop tripping over it,
                    # then try the run parked behind it.
                    await self._fail_undispatchable(session, run_orm.run_id, exc)
                    continue
                run_orm.status = "pending"
                # updated_at, so the stuck-pending reaper measures time since promotion, not since queueing.
                run_orm.updated_at = datetime.now(UTC)
                await set_thread_status(session, thread_id, "busy")
                await session.commit()
            logger.info("Dispatched queued run", run_id=job.identity.run_id, thread_id=thread_id)
            await self.submit(job)
            return

    @staticmethod
    async def _fail_undispatchable(session: AsyncSession, run_id: str, exc: Exception) -> None:
        """End a parked run whose stored job cannot be rebuilt as ``error``: commit, report it and close
        the stream a client may hold on it, as for any run ended outside an executor."""
        message = f"Queued run cannot be dispatched: {exc!r}"
        outcome = RunOutcome(status="error", error={"error": type(exc).__name__, "message": message})
        ended = await end_runs(session, outcome, RunORM.run_id == run_id)
        await session.commit()
        report_ended(ended, outcome)
        logger.error("Queued run cannot be dispatched, marked error", run_id=run_id, error=repr(exc))
        try:
            # The stream gets no exception detail, as for a run that fails while executing.
            error_type = type(exc).__name__
            await streaming_service.signal_run_error(run_id, f"{error_type}: execution failed", error_type)
        except (RedisError, OSError):
            logger.exception("Failed to close an undispatchable run's stream", run_id=run_id)

    async def recover_stranded_queues(self) -> list[str]:
        """Promote the queue of every thread whose dispatch was lost (a queued run, nothing occupying
        the thread); the recovery sweeps call this once per pass. Returns the threads it tried."""
        async with _get_session_maker()() as session:
            thread_ids = list((await session.scalars(stranded_queues_stmt())).all())
        if thread_ids:
            logger.warning("Dispatching stranded queued runs", thread_count=len(thread_ids))
        for thread_id in thread_ids:
            try:
                await self.dispatch_next_for_thread(thread_id)
            except Exception:  # one bad row must not stall the other threads
                logger.exception("Failed to dispatch stranded queued run", thread_id=thread_id)
        return thread_ids
