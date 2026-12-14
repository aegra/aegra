"""Redis-backed executor with concurrent async execution and lease-based crash recovery.

Production mode (REDIS_BROKER_ENABLED=true). Each worker loop dequeues
run_ids from Redis via BLPOP and spawns up to N_JOBS_PER_WORKER
concurrent asyncio tasks. Each task acquires a lease, executes the
graph with periodic heartbeats, and releases the lease on completion.
If a worker crashes, the lease expires and a background reaper
re-enqueues the run.
"""

import asyncio
import contextlib
import contextvars
import os
import re
import socket
from datetime import UTC, datetime, timedelta

import structlog
from asgi_correlation_id import correlation_id
from redis import RedisError
from sqlalchemy import and_, or_, select, tuple_, update
from sqlalchemy.exc import DBAPIError, DisconnectionError, ProgrammingError
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError

from aegra_api.core.active_runs import RunAttempt, active_attempts, finish_before_cancel
from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import _get_session_maker
from aegra_api.core.redis_manager import redis_manager
from aegra_api.models.run_job import RunJob
from aegra_api.observability.span_enrichment import merge_run_metadata, prepare_run_otel_trace, set_trace_context
from aegra_api.services.base_executor import BaseExecutor
from aegra_api.services.run_completion import notify_run_completed
from aegra_api.services.run_executor import (
    _TIMEOUT_ERROR,
    execute_run,
)
from aegra_api.services.run_status import finalize_run
from aegra_api.services.webhook_delivery import job_for_run
from aegra_api.settings import settings

logger = structlog.getLogger(__name__)

# Terminal run states (kept local to avoid circular import with run_waiters -> executor)
_TERMINAL_STATUSES = frozenset({"success", "error", "interrupted"})
_POST_COMMIT_TIMEOUT_SECONDS = 30.0
_RUN_ID_PATTERN = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def _is_valid_run_id(value: str) -> bool:
    """Check if a string is a valid UUID v4 hex format."""
    return bool(_RUN_ID_PATTERN.match(value))


async def _cleanup_cancelled_execution(attempt: RunAttempt, execution_task: asyncio.Task[None]) -> None:
    """Stop execution and persist an explicit cancellation when applicable."""
    if not execution_task.done():
        execution_task.cancel()
    await asyncio.gather(execution_task, return_exceptions=True)

    run_id = attempt.run_id
    if not attempt.cancelled or attempt.lost or attempt.completed:
        return

    try:
        identity = await _get_run_identity(run_id)
        if identity is None:
            return

        thread_id, user_id = identity
        finalized = await finalize_run(
            run_id,
            thread_id,
            user_id=user_id,
            status="interrupted",
            thread_status="idle",
            output={},
            webhook_job=await _load_webhook_job(run_id),
            attempt=attempt,
        )
        if finalized:
            await notify_run_completed(run_id, "interrupted")
    except Exception:
        logger.exception("Failed to persist explicit run cancellation", run_id=run_id)


class WorkerExecutor(BaseExecutor):
    """Dispatches runs via Redis List; workers consume with BLPOP + semaphore."""

    def __init__(self) -> None:
        self._worker_tasks: list[asyncio.Task[None]] = []
        # A task cancelled before it starts still needs to return its queue item.
        self._job_tasks: dict[asyncio.Task[None], RunAttempt] = {}
        self._running = False
        self._instance_id = f"{socket.gethostname()}-{os.getpid()}"

    # ------------------------------------------------------------------
    # Submit (API side)
    # ------------------------------------------------------------------

    async def submit(self, job: RunJob) -> None:
        client = redis_manager.get_client()
        await client.rpush(settings.worker.WORKER_QUEUE_KEY, job.identity.run_id)  # type: ignore[arg-type]
        logger.info(
            "Enqueued run_id to job queue",
            run_id=job.identity.run_id,
            queue=settings.worker.WORKER_QUEUE_KEY,
        )

    # ------------------------------------------------------------------
    # Wait for completion (API side)
    # ------------------------------------------------------------------

    async def wait_for_completion(self, run_id: str, *, timeout: float = 300.0) -> None:
        """Wait for a run to finish by polling a Redis done-key with DB fallback."""
        done_key = f"{settings.redis.REDIS_CHANNEL_PREFIX}done:{run_id}"
        client = redis_manager.get_client()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        poll_count = 0

        while loop.time() < deadline:
            try:
                if await client.exists(done_key):
                    return
            except RedisError:
                pass

            poll_count += 1
            if poll_count % 2 == 0 and await _is_run_terminal(run_id):
                return

            await asyncio.sleep(2.0)

        raise TimeoutError(f"Run {run_id} did not complete within {timeout}s")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._running = True
        count = settings.worker.WORKER_COUNT
        if count == 0:
            logger.warning(
                "WORKER_COUNT=0: no workers on this instance, runs will queue until another instance picks them up"
            )
        for idx in range(count):
            name = f"{self._instance_id}-worker-{idx}"
            task = asyncio.create_task(self._worker_loop(name))
            self._worker_tasks.append(task)

        max_concurrent = count * settings.worker.N_JOBS_PER_WORKER
        logger.info(
            "Worker executor started",
            worker_count=count,
            jobs_per_worker=settings.worker.N_JOBS_PER_WORKER,
            max_concurrent=max_concurrent,
            instance=self._instance_id,
        )

    async def stop(self) -> None:
        self._running = False
        drain_timeout = settings.worker.WORKER_DRAIN_TIMEOUT

        # Wait for in-flight job tasks to finish
        drained: list[RunAttempt] = []
        if self._job_tasks:
            logger.info("Draining in-flight jobs", count=len(self._job_tasks))
            _, pending = await asyncio.wait(set(self._job_tasks), timeout=drain_timeout)
            if pending:
                # Requeue drain survivors instead of finalizing work that a
                # plain crash would recover (#474).
                for task in pending:
                    attempt = self._job_tasks[task]
                    # Completed runs can stop sending notifications but must never be requeued.
                    if not attempt.completed and not attempt.cancelled and not attempt.lost:
                        attempt.draining = True
                        drained.append(attempt)
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

        # Cancel worker loops before the requeue push: a loop still blocked in
        # BLPOP would steal the handed-off jobs back onto this dying instance.
        for task in self._worker_tasks:
            task.cancel()
        if self._worker_tasks:
            await asyncio.gather(*self._worker_tasks, return_exceptions=True)

        if drained:
            await _requeue_drained_runs(drained)

        self._worker_tasks.clear()
        self._job_tasks.clear()
        logger.info("Worker executor stopped", instance=self._instance_id)

    # ------------------------------------------------------------------
    # Worker loop (dequeue + spawn concurrent tasks)
    # ------------------------------------------------------------------

    async def _worker_loop(self, worker_name: str) -> None:
        """Dequeue run_ids and spawn concurrent execution tasks.

        Each worker loop manages a semaphore that limits concurrent runs
        to N_JOBS_PER_WORKER. When all slots are busy, the loop blocks
        on semaphore.acquire until a slot frees up.
        """
        n_jobs = settings.worker.N_JOBS_PER_WORKER
        if n_jobs <= 0:
            raise ValueError(f"N_JOBS_PER_WORKER must be >= 1, got {n_jobs}")
        semaphore = asyncio.Semaphore(n_jobs)
        logger.info(
            "Worker started",
            worker=worker_name,
            max_concurrent=settings.worker.N_JOBS_PER_WORKER,
        )

        while self._running:
            try:
                await semaphore.acquire()

                if not self._running:
                    semaphore.release()
                    break

                run_id = await self._dequeue()
                if run_id is None:
                    semaphore.release()
                    continue

                if not _is_valid_run_id(run_id):
                    logger.warning("Invalid run_id dequeued, discarding", value=run_id[:64])
                    semaphore.release()
                    continue

                attempt = RunAttempt(run_id, worker_name)
                if not self._running:
                    # Dequeued while shutdown was already underway: hand it back
                    # rather than start untracked work on a terminating instance.
                    await _requeue_drained_runs([attempt])
                    semaphore.release()
                    break

                task = asyncio.create_task(self._execute_and_release(attempt, semaphore))
                self._job_tasks[task] = attempt
                task.add_done_callback(lambda t: self._job_tasks.pop(t, None))

            except asyncio.CancelledError:
                break
            except Exception:
                semaphore.release()
                logger.exception("Unexpected error in worker loop", worker=worker_name)
                await asyncio.sleep(1.0)

        logger.info("Worker stopped", worker=worker_name)

    async def _execute_and_release(
        self,
        attempt: RunAttempt,
        semaphore: asyncio.Semaphore,
    ) -> None:
        """Execute a run with lease + timeout, then release the semaphore slot."""
        run_id, worker_name = attempt.run_id, attempt.worker_name
        current_task = asyncio.current_task()
        if current_task is not None:
            active_attempts[current_task] = attempt
        execution_task = asyncio.create_task(self._execute_with_lease(attempt))
        try:
            done, _ = await asyncio.wait(
                {execution_task},
                timeout=settings.worker.BG_JOB_TIMEOUT_SECS,
            )
            if execution_task not in done and attempt.completed:
                # The status is committed; only completion signals remain, and Redis has no socket timeout.
                done, _ = await asyncio.wait({execution_task}, timeout=_POST_COMMIT_TIMEOUT_SECONDS)
            if execution_task in done:
                await execution_task
            elif attempt.completed:
                logger.warning(
                    "Completion signals exceeded their deadline, cancelling", worker=worker_name, run_id=run_id
                )
                execution_task.cancel()
                await asyncio.gather(execution_task, return_exceptions=True)
            else:
                logger.error(
                    "Job exceeded timeout, killing",
                    worker=worker_name,
                    run_id=run_id,
                    timeout_secs=settings.worker.BG_JOB_TIMEOUT_SECS,
                )
                attempt.timed_out = True
                execution_task.cancel()
                await asyncio.gather(execution_task, return_exceptions=True)

                if attempt.lost or attempt.completed:
                    return
                identity = await _get_run_identity(run_id)
                if identity is not None:
                    thread_id, user_id = identity
                    finalized = await finalize_run(
                        run_id,
                        thread_id,
                        user_id=user_id,
                        status="error",
                        thread_status="error",
                        error=_TIMEOUT_ERROR,
                        error_type="TimeoutError",
                        webhook_job=await _load_webhook_job(run_id),
                        attempt=attempt,
                    )
                    if finalized:
                        await notify_run_completed(run_id, "error", error_type="TimeoutError")
        except asyncio.CancelledError:
            logger.info("Job task cancelled", worker=worker_name, run_id=run_id)
            cleanup_task = asyncio.create_task(_cleanup_cancelled_execution(attempt, execution_task))
            await finish_before_cancel(cleanup_task)
            raise
        except Exception:
            logger.exception("Unexpected error in job execution", run_id=run_id)
        finally:
            if current_task is not None:
                active_attempts.pop(current_task, None)
            semaphore.release()

    # ------------------------------------------------------------------
    # Job execution (lease + heartbeat)
    # ------------------------------------------------------------------

    async def _dequeue(self) -> str | None:
        """BLPOP on the blocking client. Any Redis error, timeout included, falls back to Postgres:
        the block may have popped a run whose reply never arrived."""
        try:
            client = redis_manager.get_blocking_client()
            result = await client.blpop(  # type: ignore[arg-type]
                settings.worker.WORKER_QUEUE_KEY, timeout=settings.worker.BLPOP_TIMEOUT_SECONDS
            )
            if result is None:
                return None
            return result[1]
        except RedisError as exc:
            logger.warning("Redis BLPOP failed, falling back to Postgres poll", error=str(exc))
            await asyncio.sleep(settings.worker.POSTGRES_POLL_INTERVAL_SECONDS)
            return await self._poll_postgres()

    async def _execute_with_lease(self, attempt: RunAttempt) -> None:
        """Acquire lease, load job from DB, execute with heartbeat."""
        lease_acquired_at = datetime.now(UTC)
        run_id, worker_name = attempt.run_id, attempt.worker_name
        loaded = await _acquire_and_load(attempt)
        if loaded is None:
            logger.debug("Lease not acquired or job missing, skipping", run_id=run_id, worker=worker_name)
            return

        if attempt.lease_deadline is not None and asyncio.get_running_loop().time() >= attempt.lease_deadline:
            attempt.lose_claim()
            logger.warning("Lease elapsed during acquisition", run_id=run_id, worker=worker_name)
            return

        _restore_trace_context(run_id, loaded.job, loaded.trace)
        logger.info(
            "Worker picked up run",
            worker=worker_name,
            run_id=run_id,
            graph_id=loaded.job.identity.graph_id,
        )
        # Wrap execute_run in a task so the heartbeat can cancel it on
        # lease loss, preventing double execution by a second worker.
        job_task = asyncio.create_task(execute_run(loaded.job, attempt=attempt))
        attempt.job_task = job_task
        heartbeat_task = asyncio.create_task(
            _heartbeat_loop(attempt),
            context=contextvars.copy_context(),
        )

        def stop_on_heartbeat_failure(task: asyncio.Task[None]) -> None:
            if not task.cancelled() and (error := task.exception()) is not None:
                attempt.lose_claim()
                logger.error(
                    "Heartbeat stopped unexpectedly", run_id=run_id, worker=worker_name, error_type=type(error).__name__
                )

        heartbeat_task.add_done_callback(stop_on_heartbeat_failure)

        try:
            await job_task
        except asyncio.CancelledError:
            logger.info("Worker job cancelled", worker=worker_name, run_id=run_id)
        except Exception:
            logger.exception("Worker job failed", worker=worker_name, run_id=run_id)
        finally:
            # Cancel both child tasks — job_task may still be running if
            # this coroutine was cancelled by wait_for timeout (CancelledError
            # is delivered to `await job_task`, but the Task itself is not
            # cancelled automatically).
            if not job_task.done():
                job_task.cancel()
            heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(job_task, heartbeat_task, return_exceptions=True)

            elapsed = (datetime.now(UTC) - lease_acquired_at).total_seconds()
            logger.info(
                "Worker finished run",
                worker=worker_name,
                run_id=run_id,
                execution_seconds=round(elapsed, 2),
            )

    @staticmethod
    async def _poll_postgres() -> str | None:
        """Pick the oldest pending, unclaimed run from Postgres."""
        maker = _get_session_maker()
        async with maker() as session:
            run_id = await session.scalar(
                select(RunORM.run_id)
                .where(RunORM.status == "pending", RunORM.claimed_by.is_(None))
                .order_by(RunORM.created_at.asc())
                .limit(1)
            )
            return run_id


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


async def _load_webhook_job(run_id: str) -> RunJob | None:
    """The run's job when it has a webhook, read before the wrapper finalizes it.

    Once the run is terminal, stateless cleanup may delete its row, so a later read could find nothing.
    """
    maker = _get_session_maker()
    async with maker() as session:
        run = await session.scalar(select(RunORM).where(RunORM.run_id == run_id))
    return job_for_run(run) if run is not None else None


async def _get_run_identity(run_id: str) -> tuple[str, str] | None:
    """Look up the thread and tenant identity for a run."""
    maker = _get_session_maker()
    async with maker() as session:
        result = await session.execute(select(RunORM.thread_id, RunORM.user_id).where(RunORM.run_id == run_id))
        row = result.one_or_none()
        if row is None:
            return None
        return row.thread_id, row.user_id


# ------------------------------------------------------------------
# Lease operations (module-level for reuse by LeaseReaper)
# ------------------------------------------------------------------


class _LoadedRun:
    """RunJob plus raw trace metadata from execution_params."""

    __slots__ = ("job", "trace")

    def __init__(self, job: RunJob, trace: dict[str, str]) -> None:
        self.job = job
        self.trace = trace


async def _acquire_and_load(attempt: RunAttempt) -> _LoadedRun | None:
    """Acquire lease and load job in a single DB session.

    If the row is missing execution_params (data corruption / pre-migration
    row), release the claim and mark the run as errored.
    """
    run_id, worker_name = attempt.run_id, attempt.worker_name
    duration = settings.worker.LEASE_DURATION_SECONDS
    deadline = asyncio.get_running_loop().time() + duration
    lease_until = datetime.now(UTC) + timedelta(seconds=duration)
    maker = _get_session_maker()
    async with maker() as session:
        result = await session.execute(
            update(RunORM)
            .where(
                RunORM.run_id == run_id,
                RunORM.status == "pending",
                RunORM.claimed_by.is_(None),
            )
            .values(claimed_by=attempt.claim_id, lease_expires_at=lease_until, status="running")
            .returning(RunORM)
        )
        run_orm = result.scalar_one_or_none()
        if run_orm is None:
            await session.rollback()
            return None

        await session.commit()
        attempt.lease_deadline = deadline

    if run_orm.execution_params is None:
        logger.warning("Missing execution_params after lease", run_id=run_id, worker=worker_name)
        if await finalize_run(
            run_id,
            run_orm.thread_id,
            user_id=run_orm.user_id,
            status="error",
            thread_status="error",
            error="Run missing execution_params (data corruption or pre-migration row)",
            webhook_job=None,
            attempt=attempt,
        ):
            await notify_run_completed(run_id, "error")
        return None

    job = RunJob.from_run_orm(run_orm)
    trace = run_orm.execution_params.get("trace", {})
    return _LoadedRun(job=job, trace=trace)


async def _requeue_drained_runs(attempts: list[RunAttempt]) -> None:
    """Hand runs cancelled at the drain deadline back to the queue.

    Rows still 'running' were mid-execution with finalize skipped; rows still
    'pending' were dequeued but never claimed. Both must reach another instance.
    """
    claims = [(attempt.run_id, attempt.claim_id) for attempt in attempts]
    unclaimed = [attempt.run_id for attempt in attempts if attempt.lease_deadline is None]
    maker = _get_session_maker()
    async with maker() as session:
        result = await session.execute(
            update(RunORM)
            .where(
                or_(
                    and_(RunORM.status == "running", tuple_(RunORM.run_id, RunORM.claimed_by).in_(claims)),
                    and_(RunORM.status == "pending", RunORM.claimed_by.is_(None), RunORM.run_id.in_(unclaimed)),
                )
            )
            .values(status="pending", claimed_by=None, lease_expires_at=None)
            .returning(RunORM.run_id)
        )
        reset_ids = [row[0] for row in result.fetchall()]
        await session.commit()

    if not reset_ids:
        return

    logger.info("Requeueing drained runs for another instance", count=len(reset_ids), run_ids=reset_ids)
    pushed = 0
    try:
        client = redis_manager.get_client()
        for run_id in reset_ids:
            await client.rpush(settings.worker.WORKER_QUEUE_KEY, run_id)  # type: ignore[arg-type]
            pushed += 1
    except RedisError:
        # Rows are already pending + unclaimed: the stuck-pending reaper or the
        # Postgres poll fallback on a surviving instance picks them up.
        logger.warning(
            "Redis unavailable during drain requeue, reaper will recover",
            run_ids=reset_ids[pushed:],
        )


async def _renew_lease(attempt: RunAttempt, duration: float) -> bool:
    expiry = datetime.now(UTC) + timedelta(seconds=duration)
    maker = _get_session_maker()
    async with maker() as session:
        result = await session.execute(
            update(RunORM)
            .where(
                RunORM.run_id == attempt.run_id,
                RunORM.claimed_by == attempt.claim_id,
                RunORM.status == "running",
            )
            .values(lease_expires_at=expiry)
            .returning(RunORM.run_id)
        )
        if result.scalar_one_or_none() is None:
            attempt.lose_claim()
            return False
        await session.commit()
        return True


async def _heartbeat_loop(attempt: RunAttempt) -> None:
    interval = settings.worker.HEARTBEAT_INTERVAL_SECONDS
    duration = settings.worker.LEASE_DURATION_SECONDS
    loop = asyncio.get_running_loop()
    deadline = attempt.lease_deadline or loop.time() + duration
    retrying = False
    while not attempt.lost and not attempt.completed:
        # Acquisition and renewal can consume most of the lease. Measure the
        # heartbeat interval from when the database expiry was calculated.
        now = loop.time()
        due = min(deadline, now + interval) if retrying else deadline - duration + interval
        await asyncio.sleep(max(0, due - now))
        if attempt.lost or attempt.completed:
            return
        now = loop.time()
        if now >= deadline:
            if retrying:
                attempt.lose_claim()
                return
            # An overdue wakeup alone does not revoke a claim. Give a delayed heartbeat
            # one bounded chance to renew if PostgreSQL has not handed it off.
            deadline = now + interval
        # A blocked connection or rollback must not delay cancellation of the graph.
        watchdog = loop.call_at(deadline, attempt.lose_claim)
        try:
            next_deadline = now + duration
            if not await _renew_lease(attempt, duration):
                logger.warning("Lease lost", run_id=attempt.run_id, worker=attempt.worker_name)
                return
            deadline = next_deadline
            retrying = False
        except (OSError, DBAPIError, DisconnectionError, SQLAlchemyTimeoutError) as exc:
            if isinstance(exc, ProgrammingError):
                raise
            retrying = True
            logger.warning(
                "Heartbeat lease extension failed",
                run_id=attempt.run_id,
                worker=attempt.worker_name,
                error_type=type(exc).__name__,
            )
        finally:
            watchdog.cancel()


async def _is_run_terminal(run_id: str) -> bool:
    """Check if a run has reached a terminal state in the DB."""
    maker = _get_session_maker()
    async with maker() as session:
        run_orm = await session.scalar(select(RunORM).where(RunORM.run_id == run_id))
        if run_orm is None:
            return True
        return run_orm.status in _TERMINAL_STATUSES


def _restore_trace_context(run_id: str, job: RunJob, trace: dict[str, str]) -> None:
    """Restore OTEL and structlog trace context for a worker-executed run.

    Clears previous context first to prevent bleed between concurrent
    jobs processed by the same worker.  User-supplied ``run_metadata`` is
    merged with the system runtime keys; system keys win on collision —
    see :func:`merge_run_metadata`.
    """
    structlog.contextvars.clear_contextvars()

    original_request_id = trace.get("correlation_id", "")
    if original_request_id:
        correlation_id.set(original_request_id)

    prepare_run_otel_trace(run_id)

    system_metadata: dict[str, str | int | float | bool] = {
        "run_id": run_id,
        "thread_id": job.identity.thread_id,
        "graph_id": job.identity.graph_id,
    }
    # Gate on non-empty: requests without an upstream correlation-id header
    # leave ``original_request_id`` as ``""`` — including the empty string
    # would emit a noisy ``langfuse.trace.metadata.original_request_id=""``
    # attribute on every such trace.
    if original_request_id:
        system_metadata["original_request_id"] = original_request_id
    set_trace_context(
        user_id=job.user.identity,
        session_id=job.identity.thread_id,
        trace_name=job.identity.graph_id,
        metadata=merge_run_metadata(job.run_metadata, system_metadata),
    )

    structlog.contextvars.bind_contextvars(
        run_id=run_id,
        thread_id=job.identity.thread_id,
        graph_id=job.identity.graph_id,
        user_id=job.user.identity,
        original_request_id=original_request_id,
    )
