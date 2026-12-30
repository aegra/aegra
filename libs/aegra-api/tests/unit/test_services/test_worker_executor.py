"""Unit tests for worker_executor service."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from redis import ConnectionError as RedisConnectionError
from redis import TimeoutError as RedisTimeoutError

from aegra_api.core.active_runs import active_runs, explicit_run_cancellations
from aegra_api.core.orm import Run as RunORM
from aegra_api.models.auth import User
from aegra_api.models.run_job import RunBehavior, RunExecution, RunIdentity, RunJob
from aegra_api.observability.span_enrichment import _run_trace_id
from aegra_api.services.run_executor import (
    _lease_loss_cancellations,
    _shutdown_cancellations,
    _timeout_cancellations,
)
from aegra_api.services.worker_executor import (
    WorkerExecutor,
    _acquire_and_load,
    _heartbeat_loop,
    _is_run_terminal,
    _is_valid_run_id,
    _load_webhook_job,
    _LoadedRun,
    _release_lease,
    _requeue_drained_runs,
    _restore_trace_context,
)
from aegra_api.settings import settings

MODULE = "aegra_api.services.worker_executor"


def _make_session_maker(session: AsyncMock) -> MagicMock:
    """Wrap a mock session in a context-manager-returning maker."""
    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=False)
    maker = MagicMock(return_value=ctx)
    return maker


def _make_run_job(
    *,
    run_id: str = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
    thread_id: str = "11111111-2222-3333-4444-555555555555",
    graph_id: str = "test-graph",
) -> RunJob:
    """Create a minimal RunJob for testing."""
    return RunJob(
        identity=RunIdentity(run_id=run_id, thread_id=thread_id, graph_id=graph_id),
        user=User(identity="test-user"),
        execution=RunExecution(),
        behavior=RunBehavior(),
    )


def _make_run_orm(
    *,
    run_id: str = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
    thread_id: str = "11111111-2222-3333-4444-555555555555",
    status: str = "pending",
    execution_params: dict | None = None,
) -> MagicMock:
    """Create a mock RunORM row."""
    orm = MagicMock()
    orm.run_id = run_id
    orm.thread_id = thread_id
    orm.assistant_id = "assistant-1"
    orm.created_at = None
    orm.status = status
    orm.execution_params = execution_params or {
        "graph_id": "test-graph",
        "user": {"identity": "test-user", "is_authenticated": True, "permissions": []},
        "execution": {
            "input_data": {},
            "config": {},
            "context": {},
            "stream_mode": None,
            "checkpoint": None,
            "command": None,
        },
        "behavior": {
            "interrupt_before": None,
            "interrupt_after": None,
            "multitask_strategy": None,
            "subgraphs": False,
        },
        "trace": {"correlation_id": "req-123"},
    }
    return orm


# ------------------------------------------------------------------
# _is_valid_run_id
# ------------------------------------------------------------------


class TestIsValidRunId:
    def test_returns_true_for_valid_uuid(self) -> None:
        assert _is_valid_run_id("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee") is True

    def test_returns_false_for_empty_string(self) -> None:
        assert _is_valid_run_id("") is False

    def test_returns_false_for_non_uuid_string(self) -> None:
        assert _is_valid_run_id("not-a-uuid") is False

    def test_returns_false_for_uuid_with_wrong_format(self) -> None:
        # Too short in last segment
        assert _is_valid_run_id("aaaaaaaa-bbbb-cccc-dddd-eeeeeeee") is False
        # Uppercase (pattern is lowercase hex only)
        assert _is_valid_run_id("AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE") is False


# ------------------------------------------------------------------
# _acquire_and_load
# ------------------------------------------------------------------


class TestAcquireAndLoad:
    @pytest.mark.asyncio
    async def test_returns_loaded_run_when_lease_acquired(self) -> None:
        run_orm = _make_run_orm()
        session = AsyncMock()

        # First execute: UPDATE (lease acquisition)
        update_result = MagicMock()
        update_result.rowcount = 1
        # Second call: scalar (SELECT run)
        session.execute = AsyncMock(return_value=update_result)
        session.scalar = AsyncMock(return_value=run_orm)
        session.commit = AsyncMock()
        maker = _make_session_maker(session)

        with patch(f"{MODULE}._get_session_maker", return_value=maker):
            result = await _acquire_and_load("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "worker-0")

        assert result is not None
        assert isinstance(result, _LoadedRun)
        assert result.job.identity.run_id == "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        assert result.trace == {"correlation_id": "req-123"}
        session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_returns_none_when_lease_already_taken(self) -> None:
        session = AsyncMock()
        update_result = MagicMock()
        update_result.rowcount = 0
        session.execute = AsyncMock(return_value=update_result)
        session.rollback = AsyncMock()
        maker = _make_session_maker(session)

        with patch(f"{MODULE}._get_session_maker", return_value=maker):
            result = await _acquire_and_load("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "worker-0")

        assert result is None
        session.rollback.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_returns_none_when_execution_params_is_none(self) -> None:
        run_orm = _make_run_orm()
        run_orm.execution_params = None

        session = AsyncMock()
        update_result = MagicMock()
        update_result.rowcount = 1
        session.execute = AsyncMock(return_value=update_result)
        session.scalar = AsyncMock(return_value=run_orm)
        session.commit = AsyncMock()
        maker = _make_session_maker(session)

        with patch(f"{MODULE}._get_session_maker", return_value=maker):
            result = await _acquire_and_load("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "worker-0")

        assert result is None


# ------------------------------------------------------------------
# _release_lease
# ------------------------------------------------------------------


class TestReleaseLease:
    @pytest.mark.asyncio
    async def test_clears_claimed_by_and_lease_expires_at(self) -> None:
        session = AsyncMock()
        session.execute = AsyncMock()
        session.commit = AsyncMock()
        maker = _make_session_maker(session)

        with patch(f"{MODULE}._get_session_maker", return_value=maker):
            await _release_lease("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "test-worker")

        session.execute.assert_awaited_once()
        session.commit.assert_awaited_once()


# ------------------------------------------------------------------
# _heartbeat_loop
# ------------------------------------------------------------------


class TestHeartbeatLoop:
    @pytest.mark.asyncio
    async def test_extends_lease_on_each_iteration(self) -> None:
        session = AsyncMock()
        extended = MagicMock()
        extended.one.return_value = (True, "running")
        session.execute = AsyncMock(return_value=extended)
        session.commit = AsyncMock()
        maker = _make_session_maker(session)

        call_count = 0

        async def counting_sleep(delay: float) -> None:
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                raise asyncio.CancelledError
            # Don't actually sleep

        with (
            patch(f"{MODULE}._get_session_maker", return_value=maker),
            patch(f"{MODULE}.settings") as mock_settings,
            patch(f"{MODULE}.asyncio.sleep", side_effect=counting_sleep),
        ):
            mock_settings.worker.HEARTBEAT_INTERVAL_SECONDS = 1
            mock_settings.worker.LEASE_DURATION_SECONDS = 30

            with pytest.raises(asyncio.CancelledError):
                await _heartbeat_loop("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "worker-0")

        # One iteration completed before cancellation on second sleep
        assert session.execute.await_count == 1
        assert session.commit.await_count == 1

    @pytest.mark.asyncio
    async def test_continues_loop_on_db_error(self) -> None:
        session = AsyncMock()
        session.execute = AsyncMock(side_effect=Exception("DB connection lost"))
        maker = _make_session_maker(session)

        call_count = 0

        async def counting_sleep(delay: float) -> None:
            nonlocal call_count
            call_count += 1
            if call_count >= 3:
                raise asyncio.CancelledError

        with (
            patch(f"{MODULE}._get_session_maker", return_value=maker),
            patch(f"{MODULE}.settings") as mock_settings,
            patch(f"{MODULE}.asyncio.sleep", side_effect=counting_sleep),
        ):
            mock_settings.worker.HEARTBEAT_INTERVAL_SECONDS = 1
            mock_settings.worker.LEASE_DURATION_SECONDS = 30

            with pytest.raises(asyncio.CancelledError):
                await _heartbeat_loop("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "worker-0")

        # Loop continued despite DB errors (2 iterations before cancel on 3rd sleep)
        assert session.execute.await_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("row_status", "expected_reason"),
        [
            ("running", "lease_lost"),
            ("pending", "lease_lost"),
            ("interrupted", "cancel"),
            ("success", "cancel"),
            ("error", "cancel"),
            ("timeout", "cancel"),
            (None, "cancel"),
        ],
        ids=[
            "claimed-by-another-worker",
            "requeued-by-the-reaper",
            "interrupted-by-the-api",
            "succeeded",
            "failed",
            "timed-out",
            "deleted",
        ],
    )
    async def test_lost_lease_names_lease_lost_only_while_the_run_stays_active(
        self, row_status: str | None, expected_reason: str
    ) -> None:
        """The job task's CancelledError says lease_lost only when another instance resumes
        the run; a run that ended or was deleted while the lease was expired says cancel."""
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        session = AsyncMock()
        lost = MagicMock()
        lost.one.return_value = (False, row_status)
        session.execute = AsyncMock(return_value=lost)
        session.commit = AsyncMock()
        maker = _make_session_maker(session)
        seen: list[tuple[object, ...]] = []

        async def _job() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                seen.append(exc.args)
                raise

        job_task = asyncio.create_task(_job())
        await asyncio.sleep(0)

        with (
            patch(f"{MODULE}._get_session_maker", return_value=maker),
            patch(f"{MODULE}.settings") as mock_settings,
            patch(f"{MODULE}.asyncio.sleep", side_effect=[None, asyncio.CancelledError()]),
        ):
            mock_settings.worker.HEARTBEAT_INTERVAL_SECONDS = 1
            mock_settings.worker.LEASE_DURATION_SECONDS = 30
            try:
                await _heartbeat_loop(run_id, "worker-0", job_task=job_task)
            finally:
                _lease_loss_cancellations.discard(run_id)
        await asyncio.gather(job_task, return_exceptions=True)

        assert session.execute.await_count == 1
        assert job_task.cancelled()
        assert seen == [(expected_reason,)]

    @pytest.mark.asyncio
    async def test_lost_lease_cancels_before_the_job_can_finish(self) -> None:
        """A job that would finish on the next loop turn after the lease is found lost never
        reaches its own result, so it cannot save it over the worker that now owns the run."""
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        job_may_finish = asyncio.Event()
        session = AsyncMock()
        lost = MagicMock()
        lost.rowcount = 0
        lost.one.return_value = (False, "running")

        async def _lose_lease(*_args: object) -> MagicMock:
            job_may_finish.set()
            return lost

        async def _one_loop_turn(*_args: object) -> None:
            turn = asyncio.get_running_loop().create_future()
            asyncio.get_running_loop().call_soon(turn.set_result, None)
            await turn

        session.execute = AsyncMock(side_effect=_lose_lease)
        session.commit = AsyncMock()
        session.scalar = AsyncMock(side_effect=_one_loop_turn)
        maker = _make_session_maker(session)
        seen: list[tuple[object, ...]] = []
        finished: list[bool] = []

        async def _job() -> None:
            try:
                await job_may_finish.wait()
            except asyncio.CancelledError as exc:
                seen.append(exc.args)
                raise
            finished.append(True)

        job_task = asyncio.create_task(_job())
        await asyncio.sleep(0)

        with (
            patch(f"{MODULE}._get_session_maker", return_value=maker),
            patch(f"{MODULE}.settings") as mock_settings,
            patch(f"{MODULE}.asyncio.sleep", side_effect=[None, asyncio.CancelledError()]),
        ):
            mock_settings.worker.HEARTBEAT_INTERVAL_SECONDS = 1
            mock_settings.worker.LEASE_DURATION_SECONDS = 30
            try:
                await _heartbeat_loop(run_id, "worker-0", job_task=job_task)
                marked_lost = run_id in _lease_loss_cancellations
            finally:
                _lease_loss_cancellations.discard(run_id)
        await asyncio.gather(job_task, return_exceptions=True)

        assert finished == []
        assert marked_lost
        assert job_task.cancelled()
        assert seen == [("lease_lost",)]

    @pytest.mark.asyncio
    async def test_failed_lease_statement_leaves_the_job_running_until_the_next_heartbeat(self) -> None:
        """A heartbeat whose statement fails learns nothing about the lease, so it cancels nothing and tries again."""
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        session = AsyncMock()
        lost = MagicMock()
        lost.one.return_value = (False, "running")
        session.execute = AsyncMock(side_effect=[ConnectionRefusedError(), lost])
        session.commit = AsyncMock()
        maker = _make_session_maker(session)
        seen: list[tuple[object, ...]] = []
        running_at_second_heartbeat: list[bool] = []

        async def _job() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                seen.append(exc.args)
                raise

        async def counting_sleep(delay: float) -> None:
            if session.execute.await_count == 1:
                running_at_second_heartbeat.append(not job_task.done())
            if session.execute.await_count >= 2:
                raise asyncio.CancelledError

        job_task = asyncio.create_task(_job())
        await asyncio.sleep(0)

        with (
            patch(f"{MODULE}._get_session_maker", return_value=maker),
            patch(f"{MODULE}.settings") as mock_settings,
            patch(f"{MODULE}.asyncio.sleep", side_effect=counting_sleep),
        ):
            mock_settings.worker.HEARTBEAT_INTERVAL_SECONDS = 1
            mock_settings.worker.LEASE_DURATION_SECONDS = 30
            try:
                await _heartbeat_loop(run_id, "worker-0", job_task=job_task)
            finally:
                _lease_loss_cancellations.discard(run_id)
        await asyncio.gather(job_task, return_exceptions=True)

        assert running_at_second_heartbeat == [True]
        assert session.execute.await_count == 2
        assert job_task.cancelled()
        assert seen == [("lease_lost",)]


# ------------------------------------------------------------------
# _is_run_terminal
# ------------------------------------------------------------------


class TestIsRunTerminal:
    @pytest.mark.asyncio
    async def test_returns_true_for_success(self) -> None:
        run_orm = MagicMock()
        run_orm.status = "success"
        session = AsyncMock()
        session.scalar = AsyncMock(return_value=run_orm)
        maker = _make_session_maker(session)

        with patch(f"{MODULE}._get_session_maker", return_value=maker):
            result = await _is_run_terminal("run-1")

        assert result is True

    @pytest.mark.asyncio
    async def test_returns_true_for_error(self) -> None:
        run_orm = MagicMock()
        run_orm.status = "error"
        session = AsyncMock()
        session.scalar = AsyncMock(return_value=run_orm)
        maker = _make_session_maker(session)

        with patch(f"{MODULE}._get_session_maker", return_value=maker):
            result = await _is_run_terminal("run-1")

        assert result is True

    @pytest.mark.asyncio
    async def test_returns_true_for_interrupted(self) -> None:
        run_orm = MagicMock()
        run_orm.status = "interrupted"
        session = AsyncMock()
        session.scalar = AsyncMock(return_value=run_orm)
        maker = _make_session_maker(session)

        with patch(f"{MODULE}._get_session_maker", return_value=maker):
            result = await _is_run_terminal("run-1")

        assert result is True

    @pytest.mark.asyncio
    async def test_returns_true_when_run_not_found(self) -> None:
        session = AsyncMock()
        session.scalar = AsyncMock(return_value=None)
        maker = _make_session_maker(session)

        with patch(f"{MODULE}._get_session_maker", return_value=maker):
            result = await _is_run_terminal("run-1")

        assert result is True

    @pytest.mark.asyncio
    async def test_returns_false_for_pending(self) -> None:
        run_orm = MagicMock()
        run_orm.status = "pending"
        session = AsyncMock()
        session.scalar = AsyncMock(return_value=run_orm)
        maker = _make_session_maker(session)

        with patch(f"{MODULE}._get_session_maker", return_value=maker):
            result = await _is_run_terminal("run-1")

        assert result is False

    @pytest.mark.asyncio
    async def test_returns_false_for_running(self) -> None:
        run_orm = MagicMock()
        run_orm.status = "running"
        session = AsyncMock()
        session.scalar = AsyncMock(return_value=run_orm)
        maker = _make_session_maker(session)

        with patch(f"{MODULE}._get_session_maker", return_value=maker):
            result = await _is_run_terminal("run-1")

        assert result is False

    @pytest.mark.asyncio
    async def test_returns_true_for_timeout(self) -> None:
        """A timed-out run ends the completion poll instead of holding it to the deadline."""
        run_orm = MagicMock()
        run_orm.status = "timeout"
        session = AsyncMock()
        session.scalar = AsyncMock(return_value=run_orm)
        maker = _make_session_maker(session)

        with patch(f"{MODULE}._get_session_maker", return_value=maker):
            result = await _is_run_terminal("run-1")

        assert result is True


# ------------------------------------------------------------------
# _restore_trace_context
# ------------------------------------------------------------------


class TestRestoreTraceContext:
    def setup_method(self) -> None:
        _run_trace_id.set(None)

    def teardown_method(self) -> None:
        _run_trace_id.set(None)

    def test_sets_structlog_context_vars(self) -> None:
        job = _make_run_job()
        trace = {"correlation_id": "req-abc"}

        with (
            patch(f"{MODULE}.prepare_run_otel_trace"),
            patch(f"{MODULE}.set_trace_context") as mock_set_trace,
        ):
            _restore_trace_context("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", job, trace)

        mock_set_trace.assert_called_once()
        call_kwargs = mock_set_trace.call_args.kwargs
        assert call_kwargs["user_id"] == "test-user"
        assert call_kwargs["session_id"] == "11111111-2222-3333-4444-555555555555"
        assert call_kwargs["trace_name"] == "test-graph"

    def test_clears_previous_context_before_setting_new(self) -> None:
        job = _make_run_job()
        trace = {"correlation_id": "req-abc"}
        call_order: list[str] = []

        with (
            patch(f"{MODULE}.structlog.contextvars.clear_contextvars", side_effect=lambda: call_order.append("clear")),
            patch(
                f"{MODULE}.prepare_run_otel_trace",
                side_effect=lambda _run_id: call_order.append("prepare"),
            ),
            patch(f"{MODULE}.set_trace_context", side_effect=lambda **kw: call_order.append("set_trace")),
            patch(
                f"{MODULE}.structlog.contextvars.bind_contextvars", side_effect=lambda **kw: call_order.append("bind")
            ),
            patch(f"{MODULE}.correlation_id"),
        ):
            _restore_trace_context("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", job, trace)

        assert call_order == ["clear", "prepare", "set_trace", "bind"]

    def test_prepares_deterministic_otel_trace_from_run_id(self) -> None:
        job = _make_run_job()
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

        with (
            patch(f"{MODULE}.prepare_run_otel_trace") as mock_prepare,
            patch(f"{MODULE}.set_trace_context"),
            patch(f"{MODULE}.structlog.contextvars.clear_contextvars"),
            patch(f"{MODULE}.structlog.contextvars.bind_contextvars"),
            patch(f"{MODULE}.correlation_id"),
        ):
            _restore_trace_context(run_id, job, {"correlation_id": "req-abc"})

        mock_prepare.assert_called_once_with(run_id)

    def test_user_metadata_merged_with_system_keys(self) -> None:
        """job.run_metadata is merged into the trace context metadata."""
        job = RunJob(
            identity=RunIdentity(
                run_id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                thread_id="11111111-2222-3333-4444-555555555555",
                graph_id="test-graph",
            ),
            user=User(identity="test-user"),
            run_metadata={"tenant": "acme", "feature_flag": True},
        )
        trace = {"correlation_id": "req-abc"}

        with patch(f"{MODULE}.set_trace_context") as mock_set_trace:
            _restore_trace_context("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", job, trace)

        metadata = mock_set_trace.call_args.kwargs["metadata"]
        assert metadata["tenant"] == "acme"
        assert metadata["feature_flag"] is True
        # System keys still present
        assert metadata["run_id"] == "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        assert metadata["thread_id"] == "11111111-2222-3333-4444-555555555555"
        assert metadata["graph_id"] == "test-graph"
        assert metadata["original_request_id"] == "req-abc"

    def test_user_metadata_cannot_override_system_keys(self) -> None:
        """Reserved system keys win on collision; user spoof is dropped."""
        job = RunJob(
            identity=RunIdentity(
                run_id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                thread_id="11111111-2222-3333-4444-555555555555",
                graph_id="test-graph",
            ),
            user=User(identity="test-user"),
            run_metadata={"run_id": "spoofed", "tenant": "acme"},
        )
        trace = {"correlation_id": "req-abc"}

        with patch(f"{MODULE}.set_trace_context") as mock_set_trace:
            _restore_trace_context("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", job, trace)

        metadata = mock_set_trace.call_args.kwargs["metadata"]
        assert metadata["run_id"] == "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        assert metadata["tenant"] == "acme"

    def test_empty_run_metadata_with_correlation_id_keeps_four_system_keys(self) -> None:
        """When a correlation-id is present, ``original_request_id`` is
        included in the metadata alongside the three runtime keys."""
        job = _make_run_job()  # run_metadata defaults to {}
        trace = {"correlation_id": "req-abc"}

        with patch(f"{MODULE}.set_trace_context") as mock_set_trace:
            _restore_trace_context("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", job, trace)

        metadata = mock_set_trace.call_args.kwargs["metadata"]
        assert set(metadata.keys()) == {"run_id", "thread_id", "graph_id", "original_request_id"}

    def test_missing_correlation_id_omits_original_request_id(self) -> None:
        """Requests without an upstream correlation-id header should not produce
        a ``langfuse.trace.metadata.original_request_id=""`` empty attribute."""
        job = _make_run_job()
        trace: dict[str, str] = {}  # no correlation_id

        with patch(f"{MODULE}.set_trace_context") as mock_set_trace:
            _restore_trace_context("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", job, trace)

        metadata = mock_set_trace.call_args.kwargs["metadata"]
        assert "original_request_id" not in metadata
        assert set(metadata.keys()) == {"run_id", "thread_id", "graph_id"}


# ------------------------------------------------------------------
# WorkerExecutor.submit
# ------------------------------------------------------------------


class TestWorkerExecutorSubmit:
    @pytest.mark.asyncio
    async def test_pushes_run_id_to_redis(self) -> None:
        mock_client = AsyncMock()
        mock_client.rpush = AsyncMock()

        job = _make_run_job()

        with (
            patch(f"{MODULE}.redis_manager") as mock_redis,
            patch(f"{MODULE}.settings") as mock_settings,
        ):
            mock_redis.get_client.return_value = mock_client
            mock_settings.worker.WORKER_QUEUE_KEY = "aegra:jobs"

            executor = WorkerExecutor()
            await executor.submit(job)

        mock_client.rpush.assert_awaited_once_with("aegra:jobs", "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")


# ------------------------------------------------------------------
# WorkerExecutor.wait_for_completion
# ------------------------------------------------------------------


class TestWorkerExecutorWaitForCompletion:
    @pytest.mark.asyncio
    async def test_done_key_uses_configured_channel_prefix(self) -> None:
        """Regression: done-key must derive from REDIS_CHANNEL_PREFIX, not a hardcoded string."""
        mock_client = AsyncMock()
        mock_client.exists = AsyncMock(return_value=True)

        with (
            patch(f"{MODULE}.redis_manager") as mock_redis,
            patch(f"{MODULE}.settings") as mock_settings,
        ):
            mock_redis.get_client.return_value = mock_client
            mock_settings.redis.REDIS_CHANNEL_PREFIX = "aegra:agent-foo:run:"

            executor = WorkerExecutor()
            await executor.wait_for_completion("run-1")

        mock_client.exists.assert_awaited_once_with("aegra:agent-foo:run:done:run-1")


# ------------------------------------------------------------------
# WorkerExecutor.start / stop
# ------------------------------------------------------------------


class TestWorkerExecutorStart:
    @pytest.mark.asyncio
    async def test_creates_worker_tasks(self) -> None:
        with patch(f"{MODULE}.settings") as mock_settings:
            mock_settings.worker.WORKER_COUNT = 2
            mock_settings.worker.N_JOBS_PER_WORKER = 5

            executor = WorkerExecutor()
            # Patch _worker_loop to be a no-op coroutine
            executor._worker_loop = AsyncMock()  # type: ignore[method-assign]
            await executor.start()

        assert len(executor._worker_tasks) == 2
        # Clean up tasks
        for t in executor._worker_tasks:
            t.cancel()
        await asyncio.gather(*executor._worker_tasks, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_warns_when_worker_count_zero(self) -> None:
        with (
            patch(f"{MODULE}.settings") as mock_settings,
            patch(f"{MODULE}.logger") as mock_logger,
        ):
            mock_settings.worker.WORKER_COUNT = 0
            mock_settings.worker.N_JOBS_PER_WORKER = 5

            executor = WorkerExecutor()
            await executor.start()

        mock_logger.warning.assert_called_once()
        assert "WORKER_COUNT=0" in mock_logger.warning.call_args[0][0]
        assert len(executor._worker_tasks) == 0


class TestWorkerExecutorStop:
    @pytest.mark.asyncio
    async def test_cancels_worker_tasks(self) -> None:
        with patch(f"{MODULE}.settings") as mock_settings:
            mock_settings.worker.WORKER_DRAIN_TIMEOUT = 1.0

            executor = WorkerExecutor()

            # Create some fake tasks
            async def hang_forever() -> None:
                await asyncio.sleep(9999)

            task1 = asyncio.create_task(hang_forever())
            task2 = asyncio.create_task(hang_forever())
            executor._worker_tasks = [task1, task2]

            await executor.stop()

        assert task1.cancelled()
        assert task2.cancelled()
        assert len(executor._worker_tasks) == 0


# ------------------------------------------------------------------
# _execute_and_release
# ------------------------------------------------------------------


class TestExecuteAndRelease:
    @pytest.fixture(autouse=True)
    def _clear_cancellation_state(self) -> Iterator[None]:
        active_runs.clear()
        explicit_run_cancellations.clear()
        _shutdown_cancellations.clear()
        _timeout_cancellations.clear()
        yield
        for task in active_runs.values():
            if not task.done():
                task.cancel()
        active_runs.clear()
        explicit_run_cancellations.clear()
        _shutdown_cancellations.clear()
        _timeout_cancellations.clear()

    @pytest.mark.asyncio
    async def test_registers_in_active_runs_and_cleans_up(self) -> None:
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()  # Pre-acquire so we can verify release

        executor = WorkerExecutor()

        registered_in_active: bool = False

        async def mock_execute_with_lease(rid: str, wn: str) -> None:
            nonlocal registered_in_active
            registered_in_active = run_id in active_runs

        executor._execute_with_lease = AsyncMock(side_effect=mock_execute_with_lease)  # type: ignore[method-assign]

        with patch(f"{MODULE}.settings") as mock_settings:
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 60

            await executor._execute_and_release(run_id, "worker-0", semaphore)

        # Task was registered during execution
        assert registered_in_active is True
        # Cleaned up after execution
        assert run_id not in active_runs
        # Semaphore was released
        assert not semaphore.locked()

    @pytest.mark.asyncio
    async def test_handles_timeout_error(self) -> None:
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()

        executor = WorkerExecutor()
        timeout_marker_seen = False

        async def slow_execute(rid: str, wn: str) -> None:
            nonlocal timeout_marker_seen
            try:
                await asyncio.sleep(9999)
            except asyncio.CancelledError:
                timeout_marker_seen = run_id in _timeout_cancellations
                raise

        executor._execute_with_lease = AsyncMock(side_effect=slow_execute)  # type: ignore[method-assign]

        thread_id = "tttttttt-tttt-tttt-tttt-tttttttttttt"

        with (
            patch(f"{MODULE}.settings") as mock_settings,
            patch(
                f"{MODULE}._get_run_identity",
                new_callable=AsyncMock,
                return_value=(thread_id, "user-1"),
            ),
            patch(f"{MODULE}.finalize_run", new_callable=AsyncMock, return_value=True) as mock_finalize,
            patch(f"{MODULE}._release_lease") as mock_release,
            patch(f"{MODULE}._load_webhook_job", new_callable=AsyncMock) as mock_load,
        ):
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 0.01  # Very short timeout
            mock_release.return_value = None

            await executor._execute_and_release(run_id, "worker-0", semaphore)

        mock_load.assert_awaited_once_with(run_id)
        mock_finalize.assert_awaited_once_with(
            run_id,
            thread_id,
            user_id="user-1",
            status="error",
            thread_status="error",
            error="Job exceeded maximum execution time",
            error_type="TimeoutError",
            webhook_job=mock_load.return_value,
        )
        mock_release.assert_awaited_once_with(run_id, "worker-0")
        assert timeout_marker_seen is True
        # Semaphore released even on timeout
        assert not semaphore.locked()
        # Cleaned up
        assert run_id not in active_runs
        assert run_id not in _timeout_cancellations

    @pytest.mark.asyncio
    async def test_timeout_names_timeout_to_the_execution(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The execution cut by BG_JOB_TIMEOUT_SECS sees CancelledError("timeout"):
        the run fails here, nothing resumes it."""
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        seen: list[tuple[object, ...]] = []

        async def slow_execute(rid: str, wn: str) -> None:
            try:
                await asyncio.sleep(9999)
            except asyncio.CancelledError as exc:
                seen.append(exc.args)
                raise

        monkeypatch.setattr(executor, "_execute_with_lease", AsyncMock(side_effect=slow_execute))

        with (
            patch(f"{MODULE}.settings") as mock_settings,
            patch(
                f"{MODULE}._get_run_identity",
                new_callable=AsyncMock,
                return_value=("tttttttt-tttt-tttt-tttt-tttttttttttt", "user-1"),
            ),
            patch(f"{MODULE}._load_webhook_job", new_callable=AsyncMock, return_value=None),
            patch(f"{MODULE}.finalize_run", new_callable=AsyncMock),
            patch(f"{MODULE}._release_lease", new_callable=AsyncMock),
        ):
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 0.01
            await executor._execute_and_release(run_id, "worker-0", semaphore)

        assert seen == [("timeout",)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("marked_as", "expected_reason"),
        [
            ("explicit", "cancel"),
            ("shutdown", "requeue"),
            ("explicit-and-shutdown", "cancel"),
            ("unmarked", "cancel"),
        ],
    )
    async def test_cancelled_job_names_the_reason_to_its_execution(
        self, marked_as: str, expected_reason: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The execution's CancelledError says why it stops: a drain survivor resumes
        on another instance, everything else (a racing user cancel included) ends here."""
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        started = asyncio.Event()
        seen: list[tuple[object, ...]] = []

        async def long_running(rid: str, worker_name: str) -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                seen.append(exc.args)
                raise

        monkeypatch.setattr(executor, "_execute_with_lease", AsyncMock(side_effect=long_running))
        if "explicit" in marked_as:
            explicit_run_cancellations.add(run_id)
        if "shutdown" in marked_as:
            _shutdown_cancellations.add(run_id)

        with (
            patch(f"{MODULE}.settings") as mock_settings,
            patch(
                f"{MODULE}._get_run_identity",
                new_callable=AsyncMock,
                return_value=("tttttttt-tttt-tttt-tttt-tttttttttttt", "user-1"),
            ),
            patch(f"{MODULE}._load_webhook_job", new_callable=AsyncMock, return_value=None),
            patch(f"{MODULE}.finalize_run", new_callable=AsyncMock, return_value=True),
        ):
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 60
            task = asyncio.create_task(executor._execute_and_release(run_id, "worker-0", semaphore))
            await asyncio.wait_for(started.wait(), timeout=1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert seen == [(expected_reason,)]
        assert not semaphore.locked()

    @pytest.mark.asyncio
    async def test_explicit_cancel_reads_the_job_before_its_finalize_lets_cleanup_delete_the_row(self) -> None:
        # Stateless cleanup may delete the run as soon as it is terminal, so the job must be read first.
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        executor._execute_with_lease = AsyncMock(side_effect=asyncio.CancelledError)  # type: ignore[method-assign]
        explicit_run_cancellations.add(run_id)
        calls: list[str] = []

        async def _load(rid: str) -> object:
            calls.append("load")
            return "job"

        async def _finalize(*_args: object, **_kwargs: object) -> bool:
            calls.append("finalize")
            return True

        with (
            patch(f"{MODULE}.settings") as mock_settings,
            patch(f"{MODULE}._get_run_identity", new_callable=AsyncMock, return_value=("thread-1", "user-1")),
            patch(f"{MODULE}._load_webhook_job", new_callable=AsyncMock, side_effect=_load),
            patch(f"{MODULE}.finalize_run", new_callable=AsyncMock, side_effect=_finalize) as mock_finalize,
        ):
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 60
            with pytest.raises(asyncio.CancelledError):
                await executor._execute_and_release(run_id, "worker-0", semaphore)

        assert calls == ["load", "finalize"]
        assert mock_finalize.await_args.kwargs["webhook_job"] == "job"

    @pytest.mark.asyncio
    async def test_explicit_cancel_before_execution_reconciles_database(self) -> None:
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        thread_id = "tttttttt-tttt-tttt-tttt-tttttttttttt"
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        executor._execute_with_lease = AsyncMock(side_effect=asyncio.CancelledError)  # type: ignore[method-assign]
        explicit_run_cancellations.add(run_id)

        with (
            patch(f"{MODULE}.settings") as mock_settings,
            patch(
                f"{MODULE}._get_run_identity",
                new_callable=AsyncMock,
                return_value=(thread_id, "user-1"),
            ),
            patch(f"{MODULE}.finalize_run", new_callable=AsyncMock, return_value=True) as mock_finalize,
            patch(f"{MODULE}._load_webhook_job", new_callable=AsyncMock) as mock_load,
        ):
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 60
            with pytest.raises(asyncio.CancelledError):
                await executor._execute_and_release(run_id, "worker-0", semaphore)

        mock_finalize.assert_awaited_once_with(
            run_id,
            thread_id,
            user_id="user-1",
            status="interrupted",
            thread_status="idle",
            output={},
            webhook_job=mock_load.return_value,
        )
        assert run_id not in explicit_run_cancellations
        assert run_id not in active_runs
        assert not semaphore.locked()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure_source", ["identity", "finalize"])
    async def test_cleanup_failure_preserves_cancellation(self, failure_source: str) -> None:
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        thread_id = "tttttttt-tttt-tttt-tttt-tttttttttttt"
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        executor._execute_with_lease = AsyncMock(side_effect=asyncio.CancelledError)  # type: ignore[method-assign]
        explicit_run_cancellations.add(run_id)

        with (
            patch(f"{MODULE}.settings") as mock_settings,
            patch(
                f"{MODULE}._get_run_identity",
                new_callable=AsyncMock,
                return_value=(thread_id, "user-1"),
                side_effect=RuntimeError("database unavailable") if failure_source == "identity" else None,
            ),
            patch(
                f"{MODULE}.finalize_run",
                new_callable=AsyncMock,
                side_effect=RuntimeError("database unavailable") if failure_source == "finalize" else None,
            ),
            patch(f"{MODULE}.logger.exception") as mock_log_exception,
        ):
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 60
            with pytest.raises(asyncio.CancelledError):
                await executor._execute_and_release(run_id, "worker-0", semaphore)

        mock_log_exception.assert_called_once_with(
            "Failed to persist explicit run cancellation",
            run_id=run_id,
        )
        assert run_id not in explicit_run_cancellations
        assert run_id not in active_runs
        assert not semaphore.locked()

    @pytest.mark.asyncio
    async def test_repeated_external_cancel_waits_for_database_reconciliation(self) -> None:
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        thread_id = "tttttttt-tttt-tttt-tttt-tttttttttttt"
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        execution_started = asyncio.Event()
        finalize_started = asyncio.Event()
        allow_finalize = asyncio.Event()
        inner_cancelled = False

        async def long_running(rid: str, worker_name: str) -> None:
            nonlocal inner_cancelled
            execution_started.set()
            try:
                await asyncio.sleep(9999)
            except asyncio.CancelledError:
                inner_cancelled = True
                raise

        async def delayed_finalize(*args: object, **kwargs: object) -> bool:
            finalize_started.set()
            await allow_finalize.wait()
            return True

        executor._execute_with_lease = AsyncMock(side_effect=long_running)  # type: ignore[method-assign]
        explicit_run_cancellations.add(run_id)

        with (
            patch(f"{MODULE}.settings") as mock_settings,
            patch(
                f"{MODULE}._get_run_identity",
                new_callable=AsyncMock,
                return_value=(thread_id, "user-1"),
            ),
            patch(
                f"{MODULE}.finalize_run",
                new_callable=AsyncMock,
                side_effect=delayed_finalize,
            ) as mock_finalize,
            patch(f"{MODULE}._load_webhook_job", new_callable=AsyncMock) as mock_load,
        ):
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 60
            task = asyncio.create_task(executor._execute_and_release(run_id, "worker-0", semaphore))
            await asyncio.wait_for(execution_started.wait(), timeout=1)

            task.cancel()
            await asyncio.wait_for(finalize_started.wait(), timeout=1)
            task.cancel()
            await asyncio.sleep(0)

            assert not task.done()
            allow_finalize.set()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert inner_cancelled is True
        mock_finalize.assert_awaited_once_with(
            run_id,
            thread_id,
            user_id="user-1",
            status="interrupted",
            thread_status="idle",
            output={},
            webhook_job=mock_load.return_value,
        )
        assert run_id not in explicit_run_cancellations
        assert run_id not in active_runs
        assert not semaphore.locked()


class TestExecuteWithLease:
    @pytest.mark.asyncio
    async def test_cancels_job_task_in_finally(self) -> None:
        """Regression: when _execute_with_lease is cancelled (e.g. by wait_for
        timeout), the inner job_task must also be cancelled to prevent orphaned
        execution that corrupts run state."""
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        executor = WorkerExecutor()

        job_task_was_cancelled = False

        async def long_running_job(job: object) -> None:
            nonlocal job_task_was_cancelled
            try:
                await asyncio.sleep(9999)
            except asyncio.CancelledError:
                job_task_was_cancelled = True
                raise

        mock_loaded = MagicMock(spec=_LoadedRun)
        mock_loaded.job = _make_run_job()
        mock_loaded.trace = {}

        with (
            patch(f"{MODULE}._acquire_and_load", new_callable=AsyncMock, return_value=mock_loaded),
            patch(f"{MODULE}._restore_trace_context"),
            patch(f"{MODULE}.execute_run", side_effect=long_running_job),
            patch(f"{MODULE}._heartbeat_loop", new_callable=AsyncMock),
            patch(f"{MODULE}._release_lease", new_callable=AsyncMock),
        ):
            # Run _execute_with_lease in a task and cancel it (simulating wait_for timeout).
            # The CancelledError is caught internally by _execute_with_lease's
            # except block, so the task completes normally — but the inner
            # job_task must still have been cancelled.
            task = asyncio.create_task(executor._execute_with_lease(run_id, "worker-0"))
            await asyncio.sleep(0.05)  # Let it start
            task.cancel()
            await task  # Completes normally (CancelledError is handled internally)

        assert job_task_was_cancelled, "job_task must be cancelled when _execute_with_lease is cancelled"


class TestDequeue:
    """Tests for WorkerExecutor._dequeue BLPOP handling."""

    def _make_executor_with_blpop(self, blpop: AsyncMock) -> WorkerExecutor:
        executor = WorkerExecutor()
        executor._poll_postgres = AsyncMock(return_value="from-postgres")  # type: ignore[method-assign]
        self._client = MagicMock()
        self._client.blpop = blpop
        return executor

    @pytest.mark.asyncio
    async def test_returns_run_id_on_queue_hit(self) -> None:
        blpop = AsyncMock(return_value=("aegra:worker:queue", "run-123"))
        executor = self._make_executor_with_blpop(blpop)

        with patch(f"{MODULE}.redis_manager.get_blocking_client", return_value=self._client):
            result = await executor._dequeue()

        assert result == "run-123"
        executor._poll_postgres.assert_not_awaited()
        blpop.assert_awaited_once()
        assert blpop.await_args.kwargs["timeout"] == settings.worker.BLPOP_TIMEOUT_SECONDS

    @pytest.mark.asyncio
    async def test_returns_none_when_blpop_returns_none(self) -> None:
        blpop = AsyncMock(return_value=None)
        executor = self._make_executor_with_blpop(blpop)

        with patch(f"{MODULE}.redis_manager.get_blocking_client", return_value=self._client):
            result = await executor._dequeue()

        assert result is None
        executor._poll_postgres.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_socket_timeout_falls_back_to_postgres(self) -> None:
        """The blocking read timeout outlasts the block, so a timeout is a stall, not an idle
        queue: the BLPOP may have popped a run whose reply was lost, so poll Postgres for it."""
        blpop = AsyncMock(side_effect=RedisTimeoutError("Timeout reading from redis:6379"))
        executor = self._make_executor_with_blpop(blpop)

        with (
            patch(f"{MODULE}.redis_manager.get_blocking_client", return_value=self._client),
            patch(f"{MODULE}.asyncio.sleep", new_callable=AsyncMock),
            patch(f"{MODULE}.logger.warning") as mock_warning,
        ):
            result = await executor._dequeue()

        assert result == "from-postgres"
        executor._poll_postgres.assert_awaited_once()
        mock_warning.assert_called_once()

    @pytest.mark.asyncio
    async def test_connection_error_falls_back_to_postgres(self) -> None:
        """A genuine Redis failure (connection lost) must still warn and fall
        back to the Postgres poll so jobs are not stranded."""
        blpop = AsyncMock(side_effect=RedisConnectionError("Connection refused"))
        executor = self._make_executor_with_blpop(blpop)

        with (
            patch(f"{MODULE}.redis_manager.get_blocking_client", return_value=self._client),
            patch(f"{MODULE}.asyncio.sleep", new_callable=AsyncMock),
            patch(f"{MODULE}.logger.warning") as mock_warning,
        ):
            result = await executor._dequeue()

        assert result == "from-postgres"
        executor._poll_postgres.assert_awaited_once()
        mock_warning.assert_called_once()


# ------------------------------------------------------------------
# Drain requeue (#474)
# ------------------------------------------------------------------


class TestRequeueDrainedRuns:
    @pytest.mark.asyncio
    async def test_resets_rows_and_pushes_to_queue(self) -> None:
        session = AsyncMock()
        result = MagicMock()
        result.fetchall.return_value = [("run-1",), ("run-2",)]
        session.execute = AsyncMock(return_value=result)
        mock_client = AsyncMock()

        with (
            patch(f"{MODULE}._get_session_maker", return_value=_make_session_maker(session)),
            patch(f"{MODULE}.redis_manager") as mock_redis,
            patch(f"{MODULE}.settings") as mock_settings,
        ):
            mock_redis.get_client.return_value = mock_client
            mock_settings.worker.WORKER_QUEUE_KEY = "aegra:jobs"

            await _requeue_drained_runs(["run-1", "run-2"])

        session.commit.assert_awaited_once()
        stmt = session.execute.await_args.args[0]
        sql = str(stmt.compile())
        assert "UPDATE runs SET" in sql
        assert "runs.status IN" in sql
        assert "RETURNING runs.run_id" in sql
        assert mock_client.rpush.await_count == 2
        pushed = [call.args for call in mock_client.rpush.await_args_list]
        assert pushed == [("aegra:jobs", "run-1"), ("aegra:jobs", "run-2")]

    @pytest.mark.asyncio
    async def test_redis_outage_does_not_raise_after_rows_reset(self) -> None:
        """The DB reset commits first, so the stuck-pending reaper can recover
        even when the queue push fails."""
        session = AsyncMock()
        result = MagicMock()
        result.fetchall.return_value = [("run-1",)]
        session.execute = AsyncMock(return_value=result)
        mock_client = AsyncMock()
        mock_client.rpush = AsyncMock(side_effect=RedisConnectionError("down"))

        with (
            patch(f"{MODULE}._get_session_maker", return_value=_make_session_maker(session)),
            patch(f"{MODULE}.redis_manager") as mock_redis,
            patch(f"{MODULE}.settings") as mock_settings,
            patch(f"{MODULE}.logger.warning") as mock_warning,
        ):
            mock_redis.get_client.return_value = mock_client
            mock_settings.worker.WORKER_QUEUE_KEY = "aegra:jobs"

            await _requeue_drained_runs(["run-1"])

        session.commit.assert_awaited_once()
        mock_warning.assert_called_once()

    @pytest.mark.asyncio
    async def test_no_rows_reset_skips_queue_push(self) -> None:
        """Runs that finalized during the drain (user cancel, completion) are
        terminal, so nothing is reset and nothing is pushed."""
        session = AsyncMock()
        result = MagicMock()
        result.fetchall.return_value = []
        session.execute = AsyncMock(return_value=result)

        with (
            patch(f"{MODULE}._get_session_maker", return_value=_make_session_maker(session)),
            patch(f"{MODULE}.redis_manager") as mock_redis,
        ):
            await _requeue_drained_runs(["run-1"])

        mock_redis.get_client.assert_not_called()


class TestStopRequeuesDrainedRuns:
    @pytest.mark.asyncio
    async def test_stop_requeues_jobs_alive_at_drain_deadline(self) -> None:
        """Jobs still executing when the drain window closes are cancelled with
        shutdown provenance and handed to the requeue path, not finalized (#474)."""

        async def _hang() -> None:
            await asyncio.Event().wait()

        hung_task = asyncio.create_task(_hang())
        await asyncio.sleep(0)  # let it start

        executor = WorkerExecutor()
        # Mapped at creation, deliberately absent from active_runs: a task
        # cancelled before it runs must still reach the requeue.
        executor._job_tasks = {hung_task: "run-hung"}

        seen_in_flag_set: list[bool] = []

        async def _fake_requeue(run_ids: list[str]) -> None:
            seen_in_flag_set.append("run-hung" in _shutdown_cancellations)
            assert run_ids == ["run-hung"]

        try:
            with (
                patch(f"{MODULE}._requeue_drained_runs", side_effect=_fake_requeue) as mock_requeue,
                patch(f"{MODULE}.settings") as mock_settings,
            ):
                mock_settings.worker.WORKER_DRAIN_TIMEOUT = 0.05
                await executor.stop()

            mock_requeue.assert_called_once()
            assert hung_task.cancelled()
            # The flag was set before the cancel reached the task
            assert seen_in_flag_set == [True]
        finally:
            _shutdown_cancellations.discard("run-hung")

    @pytest.mark.asyncio
    async def test_stop_names_requeue_to_the_drained_execution(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The execution a drain cancels sees CancelledError("requeue"), so a graph
        can keep what the resuming instance needs instead of tearing it down."""
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        started = asyncio.Event()
        seen: list[tuple[object, ...]] = []

        async def long_running(rid: str, worker_name: str) -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                seen.append(exc.args)
                raise

        monkeypatch.setattr(executor, "_execute_with_lease", AsyncMock(side_effect=long_running))

        with (
            patch(f"{MODULE}._requeue_drained_runs", new_callable=AsyncMock) as mock_requeue,
            patch(f"{MODULE}.settings") as mock_settings,
        ):
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 60
            mock_settings.worker.WORKER_DRAIN_TIMEOUT = 0.05
            job_task = asyncio.create_task(executor._execute_and_release(run_id, "worker-0", semaphore))
            executor._job_tasks[job_task] = run_id
            await asyncio.wait_for(started.wait(), timeout=1)
            await executor.stop()

        mock_requeue.assert_awaited_once_with([run_id])
        assert job_task.cancelled()
        assert seen == [("requeue",)]

    @pytest.mark.asyncio
    async def test_stop_names_requeue_to_a_timed_out_execution_still_unwinding(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A drain deadline that lands while a timed-out execution is still unwinding
        names "requeue" to it, because the drain requeues the run and nothing ends it here."""
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        unwinding = asyncio.Event()
        seen: list[tuple[object, ...]] = []

        async def slow_unwind(rid: str, worker_name: str) -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                seen.append(exc.args)
                unwinding.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError as later:
                    seen.append(later.args)
                    raise

        monkeypatch.setattr(executor, "_execute_with_lease", AsyncMock(side_effect=slow_unwind))

        with (
            patch(f"{MODULE}._requeue_drained_runs", new_callable=AsyncMock) as mock_requeue,
            patch(
                f"{MODULE}._get_run_identity",
                new_callable=AsyncMock,
                return_value=("tttttttt-tttt-tttt-tttt-tttttttttttt", "user-1"),
            ),
            patch(f"{MODULE}._load_webhook_job", new_callable=AsyncMock, return_value=None),
            patch(f"{MODULE}.finalize_run", new_callable=AsyncMock) as mock_finalize,
            patch(f"{MODULE}._release_lease", new_callable=AsyncMock),
            patch(f"{MODULE}.settings") as mock_settings,
        ):
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 0.01
            mock_settings.worker.WORKER_DRAIN_TIMEOUT = 0.05
            job_task = asyncio.create_task(executor._execute_and_release(run_id, "worker-0", semaphore))
            executor._job_tasks[job_task] = run_id
            await asyncio.wait_for(unwinding.wait(), timeout=1)
            await executor.stop()

        mock_requeue.assert_awaited_once_with([run_id])
        mock_finalize.assert_not_awaited()
        assert job_task.cancelled()
        assert seen == [("timeout",), ("requeue",)]

    @pytest.mark.asyncio
    async def test_stop_during_the_thread_state_read_of_a_timed_out_run_names_requeue_to_the_factory_exit(
        self,
    ) -> None:
        """A run whose timeout cancel is still unwinding through the thread-state read when the
        drain deadline lands is requeued, and the graph factory's exit sees "requeue"."""
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        reading = asyncio.Event()
        seen: list[tuple[object, ...]] = []

        class _HangingStateGraph:
            async def aget_state(self, config: dict[str, Any]) -> None:
                reading.set()
                await asyncio.Event().wait()

        @asynccontextmanager
        async def fake_get_graph(*args: object, **kwargs: object) -> AsyncGenerator[_HangingStateGraph, None]:
            try:
                yield _HangingStateGraph()
            except asyncio.CancelledError as exc:
                seen.append(exc.args)
                raise

        async def hang_forever(**_kwargs: object) -> AsyncIterator[tuple[str, dict[str, object]]]:
            await asyncio.Event().wait()
            yield ("values", {})

        async def hold_heartbeat(*_args: object, **_kwargs: object) -> None:
            await asyncio.Event().wait()

        mock_service = MagicMock()
        mock_service.get_graph = fake_get_graph
        mock_auth_ctx = AsyncMock()
        mock_auth_ctx.__aenter__ = AsyncMock(return_value=None)
        mock_auth_ctx.__aexit__ = AsyncMock(return_value=False)
        loaded = _LoadedRun(job=_make_run_job(run_id=run_id), trace={})
        run_executor = "aegra_api.services.run_executor"

        with (
            patch(f"{run_executor}.get_langgraph_service", return_value=mock_service),
            patch(f"{run_executor}.start_run", new_callable=AsyncMock, return_value=True),
            patch(f"{run_executor}.finalize_run", new_callable=AsyncMock) as mock_run_finalize,
            patch(f"{run_executor}.streaming_service") as mock_streaming,
            patch(f"{run_executor}.stream_graph_events", side_effect=hang_forever),
            patch(f"{run_executor}._signal_run_done", new_callable=AsyncMock),
            patch(f"{run_executor}.with_auth_ctx", return_value=mock_auth_ctx),
            patch(f"{MODULE}._acquire_and_load", new_callable=AsyncMock, return_value=loaded),
            patch(f"{MODULE}._restore_trace_context"),
            patch(f"{MODULE}._heartbeat_loop", side_effect=hold_heartbeat),
            patch(f"{MODULE}._release_lease", new_callable=AsyncMock),
            patch(
                f"{MODULE}._get_run_identity",
                new_callable=AsyncMock,
                return_value=("11111111-2222-3333-4444-555555555555", "test-user"),
            ),
            patch(f"{MODULE}._load_webhook_job", new_callable=AsyncMock, return_value=None),
            patch(f"{MODULE}.finalize_run", new_callable=AsyncMock) as mock_finalize,
            patch(f"{MODULE}._requeue_drained_runs", new_callable=AsyncMock) as mock_requeue,
            patch(f"{MODULE}.settings") as mock_settings,
        ):
            mock_streaming.cleanup_run = AsyncMock()
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 0.01
            mock_settings.worker.WORKER_DRAIN_TIMEOUT = 0.05
            job_task = asyncio.create_task(executor._execute_and_release(run_id, "worker-0", semaphore))
            executor._job_tasks[job_task] = run_id
            await asyncio.wait_for(reading.wait(), timeout=1)
            await executor.stop()

        mock_requeue.assert_awaited_once_with([run_id])
        mock_finalize.assert_not_awaited()
        mock_run_finalize.assert_not_awaited()
        mock_streaming.cleanup_run.assert_not_awaited()
        assert job_task.cancelled()
        assert seen == [("requeue",)]

    @pytest.mark.asyncio
    async def test_stop_excludes_explicitly_cancelled_runs_from_requeue(self) -> None:
        """A user cancel that races the shutdown stays a cancel: the run must
        not be resurrected by the drain requeue."""

        async def _hang() -> None:
            await asyncio.Event().wait()

        hung_task = asyncio.create_task(_hang())
        cancelled_task = asyncio.create_task(_hang())
        await asyncio.sleep(0)

        executor = WorkerExecutor()
        executor._job_tasks = {hung_task: "run-hung", cancelled_task: "run-user-cancel"}
        explicit_run_cancellations.add("run-user-cancel")

        try:
            with (
                patch(f"{MODULE}._requeue_drained_runs", new_callable=AsyncMock) as mock_requeue,
                patch(f"{MODULE}.settings") as mock_settings,
            ):
                mock_settings.worker.WORKER_DRAIN_TIMEOUT = 0.05
                await executor.stop()

            mock_requeue.assert_awaited_once_with(["run-hung"])
            assert "run-user-cancel" not in _shutdown_cancellations
        finally:
            explicit_run_cancellations.discard("run-user-cancel")
            _shutdown_cancellations.discard("run-hung")

    @pytest.mark.asyncio
    async def test_stop_does_not_requeue_jobs_that_finish_in_time(self) -> None:
        """Jobs completing inside the drain window finalize normally."""

        async def _quick() -> None:
            await asyncio.sleep(0)

        quick_task = asyncio.create_task(_quick())
        executor = WorkerExecutor()
        executor._job_tasks = {quick_task: "run-quick"}

        with (
            patch(f"{MODULE}._requeue_drained_runs", new_callable=AsyncMock) as mock_requeue,
            patch(f"{MODULE}.settings") as mock_settings,
        ):
            mock_settings.worker.WORKER_DRAIN_TIMEOUT = 1.0
            await executor.stop()

        mock_requeue.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_stop_cancels_worker_loops_before_requeue_push(self) -> None:
        """A loop still blocked in BLPOP would steal the requeue push back onto
        this dying instance, so loops must be gone before the push happens."""

        async def _hang() -> None:
            await asyncio.Event().wait()

        job_task = asyncio.create_task(_hang())
        loop_task = asyncio.create_task(_hang())
        await asyncio.sleep(0)

        events: list[str] = []
        loop_task.add_done_callback(lambda _t: events.append("loops-stopped"))

        async def _fake_requeue(run_ids: list[str]) -> None:
            events.append("requeue")

        executor = WorkerExecutor()
        executor._job_tasks = {job_task: "run-hung"}
        executor._worker_tasks = [loop_task]

        try:
            with (
                patch(f"{MODULE}._requeue_drained_runs", side_effect=_fake_requeue),
                patch(f"{MODULE}.settings") as mock_settings,
            ):
                mock_settings.worker.WORKER_DRAIN_TIMEOUT = 0.05
                await executor.stop()

            assert events == ["loops-stopped", "requeue"]
        finally:
            _shutdown_cancellations.discard("run-hung")

    @pytest.mark.asyncio
    async def test_worker_loop_pushes_back_run_dequeued_during_shutdown(self) -> None:
        """A loop that comes out of BLPOP after shutdown began must hand the
        run back instead of starting untracked work."""
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        executor = WorkerExecutor()
        executor._running = True

        async def _dequeue_then_shutdown() -> str:
            executor._running = False
            return run_id

        executor._dequeue = _dequeue_then_shutdown  # type: ignore[method-assign]

        with (
            patch(f"{MODULE}._push_back", new_callable=AsyncMock) as mock_push_back,
            patch(f"{MODULE}.settings") as mock_settings,
        ):
            mock_settings.worker.N_JOBS_PER_WORKER = 1
            await executor._worker_loop("test-worker")

        mock_push_back.assert_awaited_once_with(run_id)
        assert not executor._job_tasks


def _session_maker_returning(run: RunORM | None) -> MagicMock:
    session = AsyncMock()
    session.scalar.return_value = run
    maker = MagicMock()
    maker.return_value.__aenter__ = AsyncMock(return_value=session)
    maker.return_value.__aexit__ = AsyncMock(return_value=False)
    return maker


def _stored_run(webhook: str | None) -> RunORM:
    job = RunJob(
        identity=RunIdentity(run_id="run-1", thread_id="thread-1", graph_id="graph-1"),
        user=User(identity="user-1"),
        behavior=RunBehavior(webhook=webhook),
    )
    return RunORM(
        run_id="run-1",
        thread_id="thread-1",
        assistant_id="asst-1",
        user_id="user-1",
        status="interrupted",
        execution_params=job.to_execution_params(),
    )


class TestLoadWebhookJob:
    @pytest.mark.asyncio
    async def test_rebuilds_the_stored_runs_job(self) -> None:
        with patch(
            f"{MODULE}._get_session_maker", return_value=_session_maker_returning(_stored_run("https://h.example/x"))
        ):
            job = await _load_webhook_job("run-1")

        assert job is not None
        assert job.identity.run_id == "run-1"
        assert job.identity.assistant_id == "asst-1"
        assert job.behavior.webhook == "https://h.example/x"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("run", [None, _stored_run(None)], ids=["row deleted", "no webhook"])
    async def test_returns_none_without_a_stored_webhook(self, run: RunORM | None) -> None:
        with patch(f"{MODULE}._get_session_maker", return_value=_session_maker_returning(run)):
            assert await _load_webhook_job("run-1") is None
