"""Tests for executor abstraction (local and worker)."""

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import get_current_span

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
        # Should return immediately, not raise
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

    @pytest.mark.asyncio
    async def test_in_process_submit_from_running_graph_isolates_child_run_metadata(self) -> None:
        """Submitting a child run via LocalExecutor from inside a running graph must not leak parent metadata."""
        import contextlib
        from collections.abc import AsyncIterator
        from typing import Any, TypedDict

        from langchain_core.runnables import RunnableConfig
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, StateGraph

        from aegra_api.services.langgraph_service import create_run_config

        class _State(TypedDict, total=False):
            seen: dict[str, Any]

        parent_run_id = str(uuid.uuid4())
        parent_thread_id = str(uuid.uuid4())
        child_run_id = str(uuid.uuid4())
        child_thread_id = str(uuid.uuid4())
        child_observed: dict[str, Any] = {}
        executor = LocalExecutor()

        def child_node(state: _State, config: RunnableConfig) -> _State:
            child_observed.update(
                {
                    "configurable_run_id": config["configurable"].get("run_id"),
                    "metadata_run_id": config["metadata"].get("run_id"),
                    "metadata_thread_id": config["metadata"].get("thread_id"),
                    "metadata_assistant_id": config["metadata"].get("assistant_id"),
                    "tags": list(config.get("tags") or []),
                }
            )
            return {"seen": dict(child_observed)}

        compiled_child = (
            StateGraph(_State)
            .add_node("child", child_node)
            .add_edge(START, "child")
            .add_edge("child", END)
            .compile(checkpointer=InMemorySaver())
        )

        child_job = RunJob(
            identity=RunIdentity(
                run_id=child_run_id,
                thread_id=child_thread_id,
                graph_id="child-graph",
                assistant_id="child-assistant",
            ),
            user=User(identity="user-1"),
            execution=RunExecution(input_data={}),
        )

        async def parent_node(state: _State, config: RunnableConfig) -> _State:
            # Simulates an in-process ASGI POST /threads/{child}/runs while inside a running parent graph.
            await executor.submit(child_job)
            await executor.wait_for_completion(child_run_id, timeout=5.0)
            return state

        compiled_parent = (
            StateGraph(_State)
            .add_node("parent", parent_node)
            .add_edge(START, "parent")
            .add_edge("parent", END)
            .compile(checkpointer=InMemorySaver())
        )

        @contextlib.asynccontextmanager
        async def fake_get_graph(*_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
            yield compiled_child

        mock_service = MagicMock()
        mock_service.get_graph = fake_get_graph

        parent_config = create_run_config(
            parent_run_id,
            parent_thread_id,
            User(identity="user-1"),
            assistant_id="parent-assistant",
            graph_id="parent-graph",
            additional_config={"tags": ["parent-tag"]},
        )

        try:
            with (
                patch("aegra_api.services.run_executor.get_langgraph_service", return_value=mock_service),
                patch("aegra_api.services.run_executor.start_run", new_callable=AsyncMock, return_value=True),
                patch("aegra_api.services.run_executor.finalize_run", new_callable=AsyncMock, return_value=True),
                patch("aegra_api.services.run_executor._signal_end_event", new_callable=AsyncMock),
                patch("aegra_api.services.run_executor._signal_run_done", new_callable=AsyncMock),
                patch("aegra_api.services.run_executor.flush_otel_spans"),
                patch("aegra_api.services.run_executor.streaming_service") as mock_streaming,
                patch("aegra_api.services.run_executor.broker_manager") as mock_broker,
            ):
                mock_streaming.put_to_broker = AsyncMock()
                mock_streaming.cleanup_run = AsyncMock()
                mock_streaming.signal_run_error = AsyncMock()
                mock_broker.allocate_event_id = AsyncMock(return_value="evt-1")

                await compiled_parent.ainvoke({}, parent_config)
        finally:
            active_runs.pop(child_run_id, None)

        assert child_observed["configurable_run_id"] == child_run_id
        assert child_observed["metadata_run_id"] == child_run_id
        assert child_observed["metadata_thread_id"] == child_thread_id
        assert child_observed["metadata_assistant_id"] == "child-assistant"
        assert "parent-tag" not in child_observed["tags"]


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
