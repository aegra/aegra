"""Tests for executor abstraction (local and worker)."""

import asyncio
import contextlib
import uuid
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import get_current_span
from sqlalchemy.exc import SQLAlchemyError

from aegra_api.core.active_runs import active_runs
from aegra_api.models.auth import User
from aegra_api.models.run_job import RunExecution, RunIdentity, RunJob
from aegra_api.observability.sampling import is_trace_id_from_run_id_enabled
from aegra_api.observability.span_enrichment import RunIdAwareIdGenerator, _run_trace_id
from aegra_api.services.local_executor import LocalExecutor
from aegra_api.settings import settings


async def _empty_async_gen():
    return
    yield  # noqa: RET504 — makes this an async generator


def _make_job(run_id: str = "run-1") -> RunJob:
    return RunJob(
        identity=RunIdentity(run_id=run_id, thread_id="thread-1", graph_id="graph-1"),
        user=User(identity="user-1"),
        execution=RunExecution(input_data={"msg": "hello"}),
    )


class TestLocalExecutor:
    @pytest.mark.asyncio
    async def test_submit_creates_task(self) -> None:
        executor = LocalExecutor()
        mock_execute = AsyncMock()

        with (
            patch("aegra_api.services.run_executor.execute_run", mock_execute),
            patch("aegra_api.services.local_executor.make_run_trace_context", return_value=None),
        ):
            job = _make_job()
            await executor.submit(job)

            assert "run-1" in active_runs
            task = active_runs.pop("run-1")
            task.cancel()

    @pytest.mark.asyncio
    async def test_wait_for_completion_returns_on_done(self) -> None:
        executor = LocalExecutor()

        # Create a task that completes immediately
        async def quick() -> None:
            pass

        task = asyncio.create_task(quick())
        active_runs["run-done"] = task
        await asyncio.sleep(0.01)

        await executor.wait_for_completion("run-done", timeout=1.0)
        active_runs.pop("run-done", None)

    @pytest.mark.asyncio
    async def test_wait_for_completion_raises_timeout_on_slow_run(self) -> None:
        """Callers distinguish a slow run from a finished one, as WorkerExecutor already allows."""
        executor = LocalExecutor()
        task = asyncio.create_task(asyncio.sleep(9999))
        active_runs["run-slow"] = task
        try:
            with pytest.raises(TimeoutError):
                await executor.wait_for_completion("run-slow", timeout=0.01)
        finally:
            task.cancel()
            active_runs.pop("run-slow", None)

    @pytest.mark.asyncio
    async def test_wait_for_completion_leaves_a_timed_out_run_running(self) -> None:
        """The wait is shielded: giving up on a run must not cancel it."""
        executor = LocalExecutor()
        task = asyncio.create_task(asyncio.sleep(9999))
        active_runs["run-shielded"] = task
        try:
            with pytest.raises(TimeoutError):
                await executor.wait_for_completion("run-shielded", timeout=0.01)
            assert not task.done()
        finally:
            task.cancel()
            active_runs.pop("run-shielded", None)

    @pytest.mark.asyncio
    async def test_wait_for_completion_returns_on_missing_run(self) -> None:
        executor = LocalExecutor()
        # Absent from active_runs and terminal/absent in DB → returns, not hang/raise.
        with patch("aegra_api.services.local_executor.is_run_finished", new_callable=AsyncMock, return_value=True):
            await executor.wait_for_completion("nonexistent", timeout=1.0)

    @pytest.mark.asyncio
    async def test_stop_cancels_active_tasks(self) -> None:
        executor = LocalExecutor()

        async def hang_forever() -> None:
            await asyncio.sleep(9999)

        task = asyncio.create_task(hang_forever())
        active_runs["run-hang"] = task

        await executor.stop()
        # Give event loop a tick to process cancellation
        await asyncio.sleep(0.01)
        assert task.done()
        active_runs.pop("run-hang", None)

    @pytest.mark.asyncio
    async def test_concurrent_runs_each_keep_own_seeded_trace_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Two LocalExecutor submits at once: each task's trace_id equals its run_id (#692)."""
        monkeypatch.delenv("OTEL_TRACES_SAMPLER", raising=False)
        monkeypatch.delenv("OTEL_TRACES_SAMPLER_ARG", raising=False)
        monkeypatch.setattr(settings.observability, "OTEL_TRACE_ID_FROM_RUN_ID", True)
        is_trace_id_from_run_id_enabled.cache_clear()
        _run_trace_id.set(None)

        run_a = "aaaaaaaa-1111-2222-3333-bbbbbbbbbbbb"
        run_b = "bbbbbbbb-2222-3333-4444-cccccccccccc"
        captured: dict[str, int] = {}

        provider = TracerProvider(id_generator=RunIdAwareIdGenerator())
        provider.add_span_processor(SimpleSpanProcessor(InMemorySpanExporter()))
        tracer = provider.get_tracer(__name__)

        async def fake_execute_run(job: RunJob) -> None:
            await asyncio.sleep(0.02)
            with tracer.start_as_current_span(f"run-{job.identity.run_id}"):
                captured[job.identity.run_id] = get_current_span().get_span_context().trace_id

        executor = LocalExecutor()
        try:
            with patch("aegra_api.services.run_executor.execute_run", new=fake_execute_run):
                await executor.submit(_make_job(run_a))
                await executor.submit(_make_job(run_b))
                await asyncio.gather(
                    executor.wait_for_completion(run_a, timeout=5.0),
                    executor.wait_for_completion(run_b, timeout=5.0),
                )

            assert captured[run_a] == uuid.UUID(run_a).int
            assert captured[run_b] == uuid.UUID(run_b).int
            assert captured[run_a] != captured[run_b]
        finally:
            provider.shutdown()
            active_runs.pop(run_a, None)
            active_runs.pop(run_b, None)
            _run_trace_id.set(None)
            is_trace_id_from_run_id_enabled.cache_clear()


class TestRunExecutorBoundaryConditions:
    """Boundary condition tests for run_executor edge cases."""

    @pytest.mark.asyncio
    async def test_empty_context_passed_as_dict_not_none(self) -> None:
        """Empty context {} must reach get_graph as {}, not None.

        Regression test: `context or None` evaluates to None because
        empty dict is falsy. Factory graphs that read context.model
        crash with AttributeError if context is None.
        """
        job = RunJob(
            identity=RunIdentity(run_id="r1", thread_id="t1", graph_id="g1"),
            user=User(identity="u1"),
            execution=RunExecution(context={}),
        )

        mock_graph = MagicMock()
        mock_graph.__aenter__ = AsyncMock(return_value=mock_graph)
        mock_graph.__aexit__ = AsyncMock(return_value=False)

        mock_service = MagicMock()
        mock_service.get_graph = MagicMock(return_value=mock_graph)

        with (
            patch("aegra_api.services.run_executor.get_langgraph_service", return_value=mock_service),
            patch("aegra_api.services.run_executor.start_run", new_callable=AsyncMock, return_value=True),
            patch("aegra_api.services.run_executor.finalize_run", new_callable=AsyncMock, return_value=True),
            patch("aegra_api.services.run_executor.streaming_service") as mock_streaming,
            patch("aegra_api.services.run_executor.stream_graph_events", return_value=_empty_async_gen()),
        ):
            mock_streaming.cleanup_run = AsyncMock()
            mock_streaming.signal_run_error = AsyncMock()

            from aegra_api.services.run_executor import execute_run

            await execute_run(job)

            # Verify context was passed as {} not None
            call_kwargs = mock_service.get_graph.call_args
            assert call_kwargs.kwargs["context"] == {}, (
                f"Expected context={{}}, got context={call_kwargs.kwargs['context']}"
            )


class TestExecutorFactory:
    def test_creates_local_when_redis_disabled(self) -> None:
        with patch("aegra_api.services.executor.settings") as mock_settings:
            mock_settings.redis.REDIS_BROKER_ENABLED = False
            from aegra_api.services.executor import _create_executor

            result = _create_executor()
            assert isinstance(result, LocalExecutor)

    def test_creates_worker_when_redis_enabled(self) -> None:
        with patch("aegra_api.services.executor.settings") as mock_settings:
            mock_settings.redis.REDIS_BROKER_ENABLED = True
            from aegra_api.services.executor import _create_executor
            from aegra_api.services.worker_executor import WorkerExecutor

            result = _create_executor()
            assert isinstance(result, WorkerExecutor)


def _maker(session: AsyncMock) -> MagicMock:
    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=False)
    return MagicMock(return_value=ctx)


class TestRecoverOrphans:
    """LocalExecutor restart recovery: the previous process's runs end as their finalizes would have."""

    @staticmethod
    def _recording_session(statements: list[Any], *, preempted: list[str], errored: list[str]) -> AsyncMock:
        """The stamped-orphan UPDATE returns ``preempted``, the error UPDATE returns ``errored``."""

        async def _exec(stmt: object, *a: object, **k: object) -> MagicMock:
            statements.append(stmt)
            sql = str(stmt.compile(compile_kwargs={"literal_binds": True}))  # type: ignore[attr-defined]
            ids = []
            if sql.startswith("UPDATE runs"):
                ids = preempted if "'interrupted'" in sql else errored
            result = MagicMock()
            # RETURNING of an ended run: run, thread, owner, execution_params, assistant, created_at.
            result.all.return_value = [(run_id, "t1", "user-1", None, "asst-1", None) for run_id in ids]
            return result

        session = AsyncMock()
        session.execute = _exec
        session.commit = AsyncMock()
        return session

    async def _recover(self, *, preempted: list[str], errored: list[str]) -> tuple[list[Any], bool]:
        executor = LocalExecutor()
        statements: list[Any] = []
        session = self._recording_session(statements, preempted=preempted, errored=errored)
        with patch("aegra_api.services.local_executor._get_session_maker", return_value=_maker(session)):
            recovered = await executor._recover_orphans()
        return statements, recovered

    @staticmethod
    def _sql(statement: Any) -> str:
        return str(statement.compile(compile_kwargs={"literal_binds": True}))

    def _thread_statuses(self, statements: list[Any]) -> list[str]:
        return [s.compile().params["status"] for s in statements if str(s).startswith("UPDATE thread ")]

    @pytest.mark.asyncio
    async def test_orphans_end_in_error_and_free_their_thread(self) -> None:
        # Their finalizes never ran: recovery ends them and resets the thread as an error finalize would.
        statements, recovered = await self._recover(preempted=[], errored=["orphan"])

        assert recovered is True
        assert self._thread_statuses(statements) == ["error"]

    @pytest.mark.asyncio
    async def test_preempted_orphan_ends_interrupted_and_thread_idle(self) -> None:
        # Worker mode (reaper, drain) ends a pre-empted run interrupted; a dev restart agrees.
        statements, _ = await self._recover(preempted=["run-1"], errored=[])

        stamped = self._sql(next(s for s in statements if str(s).startswith("UPDATE runs ")))
        assert "'interrupted'" in stamped and "_interrupt_requested_at" in stamped
        assert self._thread_statuses(statements) == ["idle"]

    @pytest.mark.asyncio
    async def test_threads_only_change_while_still_busy_from_the_orphan(self) -> None:
        # A thread with only parked runs, or paused on a HITL interrupt, must keep its status.
        statements, _ = await self._recover(preempted=[], errored=["orphan"])

        thread_update = self._sql(next(s for s in statements if str(s).startswith("UPDATE thread ")))
        assert "thread.status = 'busy'" in thread_update

    @pytest.mark.asyncio
    async def test_nothing_orphaned_touches_no_thread(self) -> None:
        statements, recovered = await self._recover(preempted=[], errored=[])

        assert recovered is True
        assert self._thread_statuses(statements) == []

    @pytest.mark.asyncio
    async def test_recovered_orphans_are_reported(self) -> None:
        with (
            patch("aegra_api.services.run_status.job_for_webhook", return_value=MagicMock(name="job")),
            patch("aegra_api.services.run_status.report_run") as mock_report,
        ):
            await self._recover(preempted=["run-pre"], errored=["orphan"])

        reported = {(c.kwargs["run_id"], c.args[1].status) for c in mock_report.call_args_list}
        assert reported == {("orphan", "error"), ("run-pre", "interrupted")}
        error_outcome = next(c.args[1] for c in mock_report.call_args_list if c.kwargs["run_id"] == "orphan")
        assert error_outcome.error == {"error": "Error", "message": "Orphaned by server restart"}

    @pytest.mark.asyncio
    async def test_runs_of_this_process_are_spared(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A retry runs while this process has its own runs: only rows last written before it
        # started, and with no task here, count as orphans.
        executor = LocalExecutor()
        executor._started_at = datetime(2026, 10, 27, tzinfo=UTC)
        live = MagicMock()
        live.done.return_value = False
        monkeypatch.setitem(active_runs, "run-live", live)
        statements: list[Any] = []
        session = self._recording_session(statements, preempted=[], errored=[])

        with patch("aegra_api.services.local_executor._get_session_maker", return_value=_maker(session)):
            assert await executor._recover_orphans() is True

        run_updates = [self._sql(s) for s in statements if str(s).startswith("UPDATE runs ")]
        assert len(run_updates) == 2  # stamped ones end interrupted, the rest in error
        for sql in run_updates:
            assert "runs.updated_at < '2026-10-27 00:00:00+00:00'" in sql
            assert "runs.run_id NOT IN ('run-live')" in sql

    @pytest.mark.asyncio
    async def test_failure_reports_unrecovered(self) -> None:
        # The sweep records the result and retries until a pass succeeds.
        executor = LocalExecutor()
        session = AsyncMock()
        session.execute = AsyncMock(side_effect=SQLAlchemyError("db down"))

        with patch("aegra_api.services.local_executor._get_session_maker", return_value=_maker(session)):
            assert await executor._recover_orphans() is False


class TestSweep:
    """The dev-mode recovery pass, run at start and then periodically (mirrors the prod reaper)."""

    @pytest.fixture(autouse=True)
    def _no_overdue_preemptions(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Ending pre-empted runs past their timeout is tested in test_run_status.
        monkeypatch.setattr(
            "aegra_api.services.local_executor.finalize_overdue_preemptions", AsyncMock(return_value=[])
        )
        monkeypatch.setattr("aegra_api.services.local_executor._get_session_maker", lambda: _maker(AsyncMock()))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("recover", [True, False])
    async def test_start_sweeps_once_and_recovers_orphans_only_when_enabled(
        self, monkeypatch: pytest.MonkeyPatch, recover: bool
    ) -> None:
        # Off by default: a second instance's live runs would look orphaned. `aegra dev` turns it on.
        monkeypatch.setattr(settings.worker, "RECOVER_ORPHANED_RUNS_ON_STARTUP", recover)
        executor = LocalExecutor()
        with (
            patch.object(executor, "_recover_orphans", new_callable=AsyncMock, return_value=False) as recover_orphans,
            patch.object(executor, "recover_stranded_queues", new_callable=AsyncMock) as stranded,
        ):
            await executor.start()
            try:
                assert executor._started_at is not None and executor._started_at.tzinfo is UTC
                assert recover_orphans.await_count == int(recover)
                assert executor._orphans_recovered is not recover  # a failed recovery is retried by the next sweep
                stranded.assert_awaited_once()  # queues orphaned with the previous process start again
                assert not executor._sweep_task.done()
            finally:
                executor._sweep_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await executor._sweep_task

    @pytest.mark.asyncio
    async def test_failed_orphan_recovery_is_retried_until_it_succeeds(self) -> None:
        executor = LocalExecutor()
        executor._orphans_recovered = False

        with (
            patch.object(executor, "_recover_orphans", new_callable=AsyncMock, side_effect=[False, True]) as recover,
            patch.object(executor, "recover_stranded_queues", new_callable=AsyncMock) as stranded,
        ):
            await executor._sweep()
            assert executor._orphans_recovered is False
            await executor._sweep()
            assert executor._orphans_recovered is True
            await executor._sweep()  # recovered: not attempted again

        assert recover.await_count == 2
        assert stranded.await_count == 3

    @pytest.mark.asyncio
    async def test_overdue_local_task_is_cancelled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The sweep ended the run's row; the in-process task that ignored its cancel is told again.
        executor = LocalExecutor()
        task = MagicMock()
        task.done.return_value = False
        monkeypatch.setitem(active_runs, "run-overdue", task)
        monkeypatch.setattr(
            "aegra_api.services.local_executor.finalize_overdue_preemptions", AsyncMock(return_value=["run-overdue"])
        )

        with patch.object(executor, "recover_stranded_queues", new_callable=AsyncMock):
            await executor._sweep()

        task.cancel.assert_called_once()

    @pytest.mark.asyncio
    async def test_a_failing_pass_does_not_raise(self) -> None:
        # Neither startup nor the periodic loop may die on it.
        executor = LocalExecutor()
        with patch.object(
            executor, "recover_stranded_queues", new_callable=AsyncMock, side_effect=ValueError("corrupt row")
        ):
            await executor._sweep()


class TestRecoverStrandedQueues:
    """The stranded-queue scan both executors' recovery sweeps share."""

    @pytest.mark.asyncio
    async def test_one_bad_thread_does_not_stop_the_others(self) -> None:
        # A corrupt-params queued row makes dispatch raise ValueError (not SQLAlchemyError).
        executor = LocalExecutor()
        session = AsyncMock()
        session.scalars = AsyncMock(return_value=MagicMock(all=MagicMock(return_value=["t1", "t2"])))

        with (
            patch("aegra_api.services.base_executor._get_session_maker", return_value=_maker(session)),
            patch.object(
                executor,
                "dispatch_next_for_thread",
                new_callable=AsyncMock,
                side_effect=ValueError("corrupt execution_params"),
            ) as mock_dispatch,
        ):
            assert await executor.recover_stranded_queues() == ["t1", "t2"]  # must NOT raise

        assert mock_dispatch.await_count == 2
