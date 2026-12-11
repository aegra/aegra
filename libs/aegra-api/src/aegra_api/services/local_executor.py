"""In-process executor using asyncio tasks.

Used in development mode (REDIS_BROKER_ENABLED=false). Runs execute
as background coroutines in the same event loop as the API server.
"""

import asyncio
import contextlib
from datetime import UTC, datetime

import structlog

from aegra_api.core.active_runs import active_runs
from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import _get_session_maker
from aegra_api.models.run_job import RunJob
from aegra_api.observability.span_enrichment import make_run_trace_context
from aegra_api.services.base_executor import BaseExecutor
from aegra_api.services.run_status import (
    ACTIVE_RUN_STATES,
    end_preempted_runs,
    end_runs,
    finalize_overdue_preemptions,
    is_run_finished,
    settle_ended_runs,
)
from aegra_api.services.webhook_delivery import RunOutcome
from aegra_api.settings import settings

logger = structlog.getLogger(__name__)

_STRANDED_SWEEP_INTERVAL_SECONDS = 30
_ORPHANED_ERROR = "Orphaned by server restart"
_QUEUED_POLL_INTERVAL_SECONDS = 0.5


class LocalExecutor(BaseExecutor):
    """Runs graphs as local asyncio tasks (single-instance dev mode)."""

    # Set by start(): runs last written before it belong to the previous process. Until one
    # orphan-recovery pass has succeeded, the periodic sweep retries it. Skipped unless
    # RECOVER_ORPHANED_RUNS_ON_STARTUP: with two instances up, the other one's runs look orphaned too.
    _started_at: datetime | None = None
    _orphans_recovered: bool = True

    async def submit(self, job: RunJob) -> None:
        # Deferred import: run_executor imports services that reference
        # the executor singleton, creating a circular chain at module level.
        from aegra_api.services.run_executor import execute_run

        trace_ctx = make_run_trace_context(
            job.identity.run_id,
            job.identity.thread_id,
            job.identity.graph_id,
            job.user.identity,
            extra_metadata=job.run_metadata,
        )
        task = asyncio.create_task(execute_run(job), context=trace_ctx)
        active_runs[job.identity.run_id] = task
        logger.info(
            "Submitted run to local executor",
            run_id=job.identity.run_id,
            task_id=id(task),
        )

    async def wait_for_completion(self, run_id: str, *, timeout: float = 300.0) -> None:
        """Raises TimeoutError past *timeout*. Polls while the run is still ``queued`` (no task yet)
        so join/wait do not return an empty result for a parked run."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        poll_count = 0
        while True:
            task = active_runs.get(run_id)
            if task is not None:
                # Shielded: the run outlives a caller that stops waiting. Its own failure
                # is recorded by execute_run, so only cancellation reaches here.
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(task), timeout=max(0.0, deadline - loop.time()))
                return
            # No task: the run is finished (popped), never existed, or still queued. The DB
            # probe decides, on the first miss and then every other tick.
            poll_count += 1
            if poll_count % 2 == 1 and await is_run_finished(run_id):
                return
            if loop.time() >= deadline:
                raise TimeoutError(f"Run {run_id} did not complete within {timeout}s")
            await asyncio.sleep(_QUEUED_POLL_INTERVAL_SECONDS)

    async def start(self) -> None:
        self._accepting = True
        self._started_at = datetime.now(UTC)
        self._orphans_recovered = not settings.worker.RECOVER_ORPHANED_RUNS_ON_STARTUP
        logger.info("Local executor started (in-process asyncio tasks)")
        await self._sweep()
        self._sweep_task = asyncio.create_task(self._sweep_loop())

    async def _sweep_loop(self) -> None:
        """Dev-mode stand-in for the lease reaper: without it a lost dispatch or a pre-empted task
        that ignores its cancel would wedge a thread's queue until restart."""
        while self._accepting:
            try:
                await asyncio.sleep(_STRANDED_SWEEP_INTERVAL_SECONDS)
            except asyncio.CancelledError:
                break
            if self._accepting:
                await self._sweep()

    async def _sweep(self) -> None:
        """One recovery pass: the previous process's runs (until that succeeds once), pre-empted runs
        past the timeout, then stranded queues. Never raises, so neither startup nor the loop dies on it."""
        try:
            if not self._orphans_recovered:
                self._orphans_recovered = await self._recover_orphans()
            for run_id in await self._finalize_overdue_preemptions():
                task = active_runs.get(run_id)
                if task is not None and not task.done():
                    task.cancel()
            await self.recover_stranded_queues()
        except Exception:
            logger.exception("Recovery sweep failed")

    @staticmethod
    async def _finalize_overdue_preemptions() -> list[str]:
        async with _get_session_maker()() as session:
            return await finalize_overdue_preemptions(session)

    async def _recover_orphans(self) -> bool:
        """End the previous process's runs (last written before this one started, no task here) as their
        finalizes would have: ``interrupted`` if a double-text had pre-empted them, else ``error``."""
        orphaned = [RunORM.status.in_(ACTIVE_RUN_STATES), RunORM.updated_at < (self._started_at or datetime.now(UTC))]
        local_ids = [run_id for run_id, task in active_runs.items() if not task.done()]
        if local_ids:
            orphaned.append(RunORM.run_id.notin_(local_ids))
        errored_outcome = RunOutcome(status="error", error={"error": "Error", "message": _ORPHANED_ERROR})
        try:
            async with _get_session_maker()() as session:
                preempted = await end_preempted_runs(session, *orphaned)
                errored = await end_runs(session, errored_outcome, *orphaned)
                await session.commit()
                if preempted or errored:
                    logger.warning("Ended runs orphaned by the previous process", count=len(preempted) + len(errored))
                await settle_ended_runs(session, preempted, RunOutcome(status="interrupted"), thread_status="idle")
                await settle_ended_runs(session, errored, errored_outcome, thread_status="error")
        except Exception:
            logger.exception("Could not recover runs orphaned by the previous process; the next sweep retries")
            return False
        return True

    async def stop(self) -> None:
        # No new promotions past this point, and any in-flight one has submitted
        # before we start cancelling — so it is drained below, not orphaned.
        await self._begin_shutdown()
        sweep_task = getattr(self, "_sweep_task", None)
        if sweep_task is not None:
            sweep_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sweep_task
        tasks_to_cancel = [task for task in active_runs.values() if not task.done()]
        for task in tasks_to_cancel:
            task.cancel()
        if tasks_to_cancel:
            logger.info("Draining cancelled tasks", count=len(tasks_to_cancel))
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)
        # Deferred import: run_executor imports services that reference the executor singleton.
        from aegra_api.services.run_executor import await_pending_finalizes

        await await_pending_finalizes()
        logger.info("Local executor stopped")
