"""Unit tests for worker_executor service."""

import asyncio
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest
from redis import ConnectionError as RedisConnectionError
from redis import TimeoutError as RedisTimeoutError

from aegra_api.core.active_runs import RunAttempt, active_attempts
from aegra_api.core.orm import Run as RunORM
from aegra_api.models.auth import User
from aegra_api.models.run_job import RunBehavior, RunExecution, RunIdentity, RunJob
from aegra_api.observability.span_enrichment import _run_trace_id
from aegra_api.services.worker_executor import (
    WorkerExecutor,
    _acquire_and_load,
    _heartbeat_loop,
    _is_run_terminal,
    _is_valid_run_id,
    _load_webhook_job,
    _LoadedRun,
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
    async def test_same_worker_reclaim_has_fresh_private_claim_id(self) -> None:
        run = _make_run_orm()
        session = AsyncMock()
        session.execute.return_value = MagicMock()
        session.execute.return_value.scalar_one_or_none.return_value = run
        with patch(f"{MODULE}._get_session_maker", return_value=_make_session_maker(session)):
            first = await _acquire_and_load(RunAttempt(run.run_id, "worker-0"))
            second = await _acquire_and_load(RunAttempt(run.run_id, "worker-0"))

        assert first is not None and second is not None
        claims = [call.args[0].compile().params["claimed_by"] for call in session.execute.await_args_list]
        assert claims[0] != claims[1]
        for claim, loaded in zip(claims, [first, second], strict=True):
            assert claim.startswith("worker-0:")
            assert UUID(claim.removeprefix("worker-0:")).version == 4
            assert loaded.job.identity.run_id == run.run_id
            assert claim not in loaded.job.model_dump_json()

    @pytest.mark.asyncio
    async def test_returns_loaded_run_when_lease_acquired(self) -> None:
        run_orm = _make_run_orm()
        session = AsyncMock()

        session.execute.return_value = MagicMock()
        session.execute.return_value.scalar_one_or_none.return_value = run_orm
        session.commit = AsyncMock()
        maker = _make_session_maker(session)

        with patch(f"{MODULE}._get_session_maker", return_value=maker):
            result = await _acquire_and_load(RunAttempt("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "worker-0"))

        assert result is not None
        assert isinstance(result, _LoadedRun)
        assert result.job.identity.run_id == "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        assert result.trace == {"correlation_id": "req-123"}
        session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_returns_none_when_lease_already_taken(self) -> None:
        session = AsyncMock()
        update_result = MagicMock()
        update_result.scalar_one_or_none.return_value = None
        session.execute = AsyncMock(return_value=update_result)
        session.rollback = AsyncMock()
        maker = _make_session_maker(session)

        with patch(f"{MODULE}._get_session_maker", return_value=maker):
            result = await _acquire_and_load(RunAttempt("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "worker-0"))

        assert result is None
        session.rollback.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_returns_none_when_execution_params_is_none(self) -> None:
        run_orm = _make_run_orm()
        run_orm.execution_params = None

        session = AsyncMock()
        session.execute.return_value = MagicMock()
        session.execute.return_value.scalar_one_or_none.return_value = run_orm
        session.commit = AsyncMock()
        maker = _make_session_maker(session)

        attempt = RunAttempt(run_orm.run_id, "worker-0")
        with (
            patch(f"{MODULE}._get_session_maker", return_value=maker),
            patch(f"{MODULE}.finalize_run", return_value=False) as finalize,
            patch(f"{MODULE}.notify_run_completed") as notify,
        ):
            result = await _acquire_and_load(attempt)

        assert result is None
        assert finalize.await_args.kwargs["attempt"] is attempt
        notify.assert_not_awaited()


# ------------------------------------------------------------------
# _heartbeat_loop
# ------------------------------------------------------------------


class TestHeartbeatLoop:
    async def test_blocked_first_renewal_stops_at_the_deadline_left_by_slow_acquisition(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        session = AsyncMock()
        renewing = asyncio.Event()

        async def blocked(statement: object) -> None:
            renewing.set()
            await asyncio.Event().wait()

        session.execute.side_effect = blocked
        attempt = RunAttempt("run", "worker")
        attempt.job_task = asyncio.create_task(asyncio.sleep(60))
        loop = asyncio.get_running_loop()
        watchdogs: list[float] = []
        schedule = loop.call_at

        def record(when: float, callback: Callable[..., object], *args: object, **kwargs: Any) -> asyncio.TimerHandle:
            if callback == attempt.lose_claim:
                watchdogs.append(when)
            return schedule(when, callback, *args, **kwargs)

        monkeypatch.setattr(loop, "call_at", record)
        with (
            patch(f"{MODULE}._get_session_maker", return_value=_make_session_maker(session)),
            patch(f"{MODULE}.settings") as config,
        ):
            config.worker.HEARTBEAT_INTERVAL_SECONDS = 10
            config.worker.LEASE_DURATION_SECONDS = 30
            # Acquisition left 15s of a 30s lease, so the first renewal is already due.
            attempt.lease_deadline = loop.time() + 15
            heartbeat = asyncio.create_task(_heartbeat_loop(attempt))
            try:
                async with asyncio.timeout(1):
                    await renewing.wait()
                assert watchdogs == [attempt.lease_deadline]
                assert not attempt.lost
                # Calling the watchdog callback stands in for waiting out the rest of the lease.
                attempt.lose_claim()
                await asyncio.gather(attempt.job_task, return_exceptions=True)
                assert attempt.job_task.cancelled()
                session.execute.assert_awaited_once()
            finally:
                heartbeat.cancel()
                attempt.job_task.cancel()
                await asyncio.gather(heartbeat, attempt.job_task, return_exceptions=True)

    @pytest.mark.parametrize("failure", ["mismatch", "blocked", "outage"])
    async def test_stops_only_the_unconfirmed_attempt(self, failure: str) -> None:
        session = AsyncMock()
        if failure == "mismatch":
            session.execute.return_value = MagicMock()
            session.execute.return_value.scalar_one_or_none.return_value = None
        elif failure == "blocked":

            async def blocked(statement: object) -> None:
                await asyncio.Event().wait()

            session.execute.side_effect = blocked
        else:
            session.execute.side_effect = OSError("database unavailable")

        stale = RunAttempt("same-run", "worker")
        stale.job_task = asyncio.create_task(asyncio.sleep(60))
        successor = asyncio.create_task(asyncio.sleep(60))
        with (
            patch(f"{MODULE}._get_session_maker", return_value=_make_session_maker(session)),
            patch(f"{MODULE}.settings") as config,
        ):
            config.worker.HEARTBEAT_INTERVAL_SECONDS = 0.01
            config.worker.LEASE_DURATION_SECONDS = 0.12
            heartbeat = asyncio.create_task(_heartbeat_loop(stale))
            try:
                done, _ = await asyncio.wait(
                    {stale.job_task, successor}, timeout=0.5, return_when=asyncio.FIRST_COMPLETED
                )
                assert done == {stale.job_task}
                assert stale.lost and stale.job_task.cancelled()
                if failure == "mismatch":
                    assert session.execute.await_count == 1
                if failure == "outage":
                    assert session.execute.await_count > 1
            finally:
                for task in (stale.job_task, successor, heartbeat):
                    task.cancel()
                await asyncio.gather(stale.job_task, successor, heartbeat, return_exceptions=True)

    async def test_transient_failure_can_recover_within_the_confirmed_window(self) -> None:
        session = AsyncMock()
        session.execute.side_effect = [OSError("unavailable"), MagicMock()]
        renewed = asyncio.Event()
        session.commit.side_effect = renewed.set
        attempt = RunAttempt("run", "worker")
        with (
            patch(f"{MODULE}._get_session_maker", return_value=_make_session_maker(session)),
            patch(f"{MODULE}.settings") as config,
        ):
            config.worker.HEARTBEAT_INTERVAL_SECONDS = 0.01
            config.worker.LEASE_DURATION_SECONDS = 1
            heartbeat = asyncio.create_task(_heartbeat_loop(attempt))
            try:
                await asyncio.wait_for(renewed.wait(), timeout=0.5)
                assert not attempt.lost
            finally:
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_extends_lease_on_each_iteration(self) -> None:
        session = AsyncMock()
        session.execute = AsyncMock(return_value=MagicMock())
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
                await _heartbeat_loop(RunAttempt("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "worker-0"))

        # One iteration completed before cancellation on second sleep
        assert session.execute.await_count == 1
        assert session.commit.await_count == 1

    @pytest.mark.asyncio
    async def test_continues_loop_on_db_error(self) -> None:
        session = AsyncMock()
        session.execute = AsyncMock(side_effect=OSError("DB connection lost"))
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
                await _heartbeat_loop(RunAttempt("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "worker-0"))

        # Loop continued despite DB errors (2 iterations before cancel on 3rd sleep)
        assert session.execute.await_count == 2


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
            patch(f"{MODULE}.redis_manager.get_client", return_value=mock_client),
            patch(f"{MODULE}.settings") as mock_settings,
        ):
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


async def test_duplicate_dequeue_does_not_unregister_the_current_attempt() -> None:
    worker = WorkerExecutor()
    current = RunAttempt("run", "worker")
    duplicate = RunAttempt("run", "worker")
    started = asyncio.Event()
    finished = asyncio.Event()

    async def execute(attempt: RunAttempt) -> None:
        if attempt is current:
            started.set()
            await finished.wait()

    with patch.object(worker, "_execute_with_lease", side_effect=execute):
        task = asyncio.create_task(worker._execute_and_release(current, asyncio.Semaphore(0)))
        try:
            await asyncio.wait_for(started.wait(), timeout=1)
            await worker._execute_and_release(duplicate, asyncio.Semaphore(0))
            assert active_attempts[task] is current
            assert not task.done()
        finally:
            finished.set()
            await task
    assert task not in active_attempts


class TestExecuteAndRelease:
    @pytest.fixture(autouse=True)
    def _clear_cancellation_state(self) -> Iterator[None]:
        active_attempts.clear()
        yield
        assert not active_attempts

    @pytest.mark.asyncio
    async def test_registers_its_attempt_and_cleans_up(self) -> None:
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        attempt = RunAttempt(run_id, "worker-0")
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()  # Pre-acquire so we can verify release

        executor = WorkerExecutor()

        registered_in_active: bool = False

        async def mock_execute_with_lease(current: RunAttempt) -> None:
            nonlocal registered_in_active
            registered_in_active = current in active_attempts.values()

        executor._execute_with_lease = AsyncMock(side_effect=mock_execute_with_lease)  # type: ignore[method-assign]

        with patch(f"{MODULE}.settings") as mock_settings:
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 60

            await executor._execute_and_release(attempt, semaphore)

        # Task was registered during execution
        assert registered_in_active is True
        # Cleaned up after execution
        assert attempt not in active_attempts.values()
        # Semaphore was released
        assert not semaphore.locked()

    @pytest.mark.asyncio
    async def test_stalled_completion_signals_after_commit_do_not_hold_the_slot(self) -> None:
        attempt = RunAttempt("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "worker-0")
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        signal_cancelled = False

        async def committed_then_stalled(current: RunAttempt) -> None:
            nonlocal signal_cancelled
            current.completed = True
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                signal_cancelled = True
                raise

        executor._execute_with_lease = AsyncMock(side_effect=committed_then_stalled)  # type: ignore[method-assign]

        with (
            patch(f"{MODULE}.settings") as mock_settings,
            patch(f"{MODULE}._POST_COMMIT_TIMEOUT_SECONDS", 0.01),
            patch(f"{MODULE}.finalize_run", new_callable=AsyncMock) as mock_finalize,
        ):
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 0.01
            async with asyncio.timeout(1):
                await executor._execute_and_release(attempt, semaphore)

        assert signal_cancelled is True
        assert attempt.timed_out is False
        mock_finalize.assert_not_awaited()
        assert not semaphore.locked()

    @pytest.mark.asyncio
    async def test_completion_signals_finishing_within_their_deadline_are_awaited(self) -> None:
        attempt = RunAttempt("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "worker-0")
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        finished = False

        async def committed_then_slow(current: RunAttempt) -> None:
            nonlocal finished
            current.completed = True
            await asyncio.sleep(0.05)
            finished = True

        executor._execute_with_lease = AsyncMock(side_effect=committed_then_slow)  # type: ignore[method-assign]

        with patch(f"{MODULE}.settings") as mock_settings:
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 0.01
            await executor._execute_and_release(attempt, semaphore)

        assert finished is True
        assert not semaphore.locked()

    @pytest.mark.asyncio
    async def test_handles_timeout_error(self) -> None:
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        attempt = RunAttempt(run_id, "worker-0")
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()

        executor = WorkerExecutor()
        timeout_marker_seen = False

        async def slow_execute(current: RunAttempt) -> None:
            nonlocal timeout_marker_seen
            try:
                await asyncio.sleep(9999)
            except asyncio.CancelledError:
                timeout_marker_seen = current.timed_out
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
            patch(f"{MODULE}._load_webhook_job", new_callable=AsyncMock) as mock_load,
        ):
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 0.01  # Very short timeout

            await executor._execute_and_release(attempt, semaphore)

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
            attempt=attempt,
        )
        assert timeout_marker_seen is True
        # Semaphore released even on timeout
        assert not semaphore.locked()
        # Cleaned up
        assert attempt not in active_attempts.values()

    @pytest.mark.asyncio
    async def test_explicit_cancel_reads_the_job_before_its_finalize_lets_cleanup_delete_the_row(self) -> None:
        # Stateless cleanup may delete the run as soon as it is terminal, so the job must be read first.
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        attempt = RunAttempt(run_id, "worker-0")
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        executor._execute_with_lease = AsyncMock(side_effect=asyncio.CancelledError)  # type: ignore[method-assign]
        attempt.cancelled = True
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
                await executor._execute_and_release(attempt, semaphore)

        assert calls == ["load", "finalize"]
        assert mock_finalize.await_args.kwargs["webhook_job"] == "job"

    @pytest.mark.asyncio
    async def test_explicit_cancel_before_execution_reconciles_database(self) -> None:
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        thread_id = "tttttttt-tttt-tttt-tttt-tttttttttttt"
        attempt = RunAttempt(run_id, "worker-0")
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        executor._execute_with_lease = AsyncMock(side_effect=asyncio.CancelledError)  # type: ignore[method-assign]
        attempt.cancelled = True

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
                await executor._execute_and_release(attempt, semaphore)

        mock_finalize.assert_awaited_once_with(
            run_id,
            thread_id,
            user_id="user-1",
            status="interrupted",
            thread_status="idle",
            output={},
            webhook_job=mock_load.return_value,
            attempt=attempt,
        )
        assert attempt not in active_attempts.values()
        assert not semaphore.locked()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure_source", ["identity", "finalize"])
    async def test_cleanup_failure_preserves_cancellation(self, failure_source: str) -> None:
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        thread_id = "tttttttt-tttt-tttt-tttt-tttttttttttt"
        attempt = RunAttempt(run_id, "worker-0")
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        executor._execute_with_lease = AsyncMock(side_effect=asyncio.CancelledError)  # type: ignore[method-assign]
        attempt.cancelled = True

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
                await executor._execute_and_release(attempt, semaphore)

        mock_log_exception.assert_called_once_with(
            "Failed to persist explicit run cancellation",
            run_id=run_id,
        )
        assert attempt not in active_attempts.values()
        assert not semaphore.locked()

    @pytest.mark.asyncio
    async def test_repeated_external_cancel_waits_for_database_reconciliation(self) -> None:
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        thread_id = "tttttttt-tttt-tttt-tttt-tttttttttttt"
        attempt = RunAttempt(run_id, "worker-0")
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()
        executor = WorkerExecutor()
        execution_started = asyncio.Event()
        finalize_started = asyncio.Event()
        allow_finalize = asyncio.Event()
        inner_cancelled = False

        async def long_running(current: RunAttempt) -> None:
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
        attempt.cancelled = True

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
            task = asyncio.create_task(executor._execute_and_release(attempt, semaphore))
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
            attempt=attempt,
        )
        assert attempt not in active_attempts.values()
        assert not semaphore.locked()


class TestExecuteWithLease:
    async def test_acquisition_that_consumed_the_entire_lease_does_not_start_a_graph(self) -> None:
        job = _make_run_job()
        attempt = RunAttempt(job.identity.run_id, "worker")
        attempt.lease_deadline = asyncio.get_running_loop().time() - 1
        with (
            patch(f"{MODULE}._acquire_and_load", return_value=_LoadedRun(job, {})),
            patch(f"{MODULE}.execute_run") as execute,
        ):
            await WorkerExecutor()._execute_with_lease(attempt)

        execute.assert_not_awaited()
        assert attempt.lost

    async def test_heartbeat_programming_error_stops_the_job_without_retry(self) -> None:
        session = AsyncMock()
        session.execute.side_effect = TypeError("invalid statement")
        job = _make_run_job()
        attempt = RunAttempt(job.identity.run_id, "worker")

        async def running(job: RunJob, *, attempt: RunAttempt) -> None:
            await asyncio.Event().wait()

        with (
            patch(f"{MODULE}._acquire_and_load", return_value=_LoadedRun(job, {})),
            patch(f"{MODULE}._get_session_maker", return_value=_make_session_maker(session)),
            patch(f"{MODULE}.settings") as config,
            patch(f"{MODULE}.execute_run", side_effect=running),
        ):
            config.worker.HEARTBEAT_INTERVAL_SECONDS = 0.01
            config.worker.LEASE_DURATION_SECONDS = 0.1
            async with asyncio.timeout(0.5):
                await WorkerExecutor()._execute_with_lease(attempt)

        assert attempt.lost and attempt.job_task is not None and attempt.job_task.cancelled()
        session.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_cancels_job_task_in_finally(self) -> None:
        """Regression: when _execute_with_lease is cancelled (e.g. by wait_for
        timeout), the inner job_task must also be cancelled to prevent orphaned
        execution that corrupts run state."""
        run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        executor = WorkerExecutor()

        job_task_was_cancelled = False

        async def long_running_job(job: object, *, attempt: RunAttempt) -> None:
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
        ):
            # Run _execute_with_lease in a task and cancel it (simulating wait_for timeout).
            # The CancelledError is caught internally by _execute_with_lease's
            # except block, so the task completes normally — but the inner
            # job_task must still have been cancelled.
            task = asyncio.create_task(executor._execute_with_lease(RunAttempt(run_id, "worker-0")))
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
            patch(f"{MODULE}.redis_manager.get_client", return_value=mock_client),
            patch(f"{MODULE}.settings") as mock_settings,
        ):
            mock_settings.worker.WORKER_QUEUE_KEY = "aegra:jobs"

            await _requeue_drained_runs([RunAttempt("run-1", "worker"), RunAttempt("run-2", "worker")])

        session.commit.assert_awaited_once()
        stmt = session.execute.await_args.args[0]
        sql = str(stmt.compile())
        assert "UPDATE runs SET" in sql
        assert "runs.status =" in sql
        assert "runs.claimed_by" in sql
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
            patch(f"{MODULE}.redis_manager.get_client", return_value=mock_client),
            patch(f"{MODULE}.settings") as mock_settings,
            patch(f"{MODULE}.logger.warning") as mock_warning,
        ):
            mock_settings.worker.WORKER_QUEUE_KEY = "aegra:jobs"

            await _requeue_drained_runs([RunAttempt("run-1", "worker")])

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
            await _requeue_drained_runs([RunAttempt("run-1", "worker")])

        mock_redis.get_client.assert_not_called()


class TestStopRequeuesDrainedRuns:
    @pytest.mark.asyncio
    async def test_stop_requeues_jobs_alive_at_drain_deadline(self) -> None:
        """Jobs still executing when the drain window closes are cancelled with
        shutdown provenance and handed to the requeue path, not finalized (#474)."""

        async def _hang() -> None:
            await asyncio.Event().wait()

        hung_task = asyncio.create_task(_hang())
        notifying = asyncio.create_task(_hang())
        await asyncio.sleep(0)  # let it start

        executor = WorkerExecutor()
        # Mapped at creation, deliberately absent from active_runs: a task
        # cancelled before it runs must still reach the requeue.
        attempt = RunAttempt("run-hung", "worker")
        completed = RunAttempt("run-finished", "worker", completed=True)
        executor._job_tasks = {hung_task: attempt, notifying: completed}

        seen_in_flag_set: list[bool] = []

        async def _fake_requeue(run_ids: list[RunAttempt]) -> None:
            seen_in_flag_set.append(attempt.draining)
            assert run_ids == [attempt]

        with (
            patch(f"{MODULE}._requeue_drained_runs", side_effect=_fake_requeue) as mock_requeue,
            patch(f"{MODULE}.settings") as mock_settings,
        ):
            mock_settings.worker.WORKER_DRAIN_TIMEOUT = 0.05
            async with asyncio.timeout(1):
                await executor.stop()

        mock_requeue.assert_called_once()
        assert hung_task.cancelled()
        assert notifying.cancelled()
        assert not completed.draining
        # The flag was set before the cancel reached the task
        assert seen_in_flag_set == [True]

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
        attempt = RunAttempt("run-hung", "worker")
        cancelled = RunAttempt("run-user-cancel", "worker", cancelled=True)
        executor._job_tasks = {hung_task: attempt, cancelled_task: cancelled}

        with (
            patch(f"{MODULE}._requeue_drained_runs", new_callable=AsyncMock) as mock_requeue,
            patch(f"{MODULE}.settings") as mock_settings,
        ):
            mock_settings.worker.WORKER_DRAIN_TIMEOUT = 0.05
            await executor.stop()

        mock_requeue.assert_awaited_once_with([attempt])
        assert not cancelled.draining

    @pytest.mark.asyncio
    async def test_stop_does_not_requeue_jobs_that_finish_in_time(self) -> None:
        """Jobs completing inside the drain window finalize normally."""

        async def _quick() -> None:
            await asyncio.sleep(0)

        quick_task = asyncio.create_task(_quick())
        executor = WorkerExecutor()
        executor._job_tasks = {quick_task: RunAttempt("run-quick", "worker")}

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

        async def _fake_requeue(run_ids: list[RunAttempt]) -> None:
            events.append("requeue")

        executor = WorkerExecutor()
        executor._job_tasks = {job_task: RunAttempt("run-hung", "worker")}
        executor._worker_tasks = [loop_task]

        with (
            patch(f"{MODULE}._requeue_drained_runs", side_effect=_fake_requeue),
            patch(f"{MODULE}.settings") as mock_settings,
        ):
            mock_settings.worker.WORKER_DRAIN_TIMEOUT = 0.05
            await executor.stop()

        assert events == ["loops-stopped", "requeue"]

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
            patch(f"{MODULE}._requeue_drained_runs", new_callable=AsyncMock) as mock_push_back,
            patch(f"{MODULE}.settings") as mock_settings,
        ):
            mock_settings.worker.N_JOBS_PER_WORKER = 1
            await executor._worker_loop("test-worker")

        mock_push_back.assert_awaited_once()
        (attempt,) = mock_push_back.await_args.args[0]
        assert attempt.run_id == run_id and attempt.lease_deadline is None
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
