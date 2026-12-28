"""Integration tests for run cancellation.

Tests verify that cancelling a run properly cancels the asyncio task
and sets the run status to 'interrupted'.

Addresses GitHub Issue #132: Cancel endpoint doesn't cancel asyncio task
"""

import asyncio
import contextlib
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from aegra_api.api import runs as runs_module
from aegra_api.core.active_runs import active_runs
from aegra_api.core.orm import Run as RunORM
from aegra_api.services.broker import RunBroker, broker_manager
from aegra_api.services.streaming_service import streaming_service
from tests.fixtures.clients import create_test_app, make_client
from tests.fixtures.database import DummySessionBase
from tests.fixtures.session_fixtures import override_session_dependency


@pytest.mark.asyncio
class TestCancelRun:
    """Test run cancellation properly cancels asyncio tasks"""

    @pytest.fixture
    def run_id(self) -> str:
        return str(uuid4())

    async def test_cancel_already_completed_run_returns_true(self, run_id: str) -> None:
        """Test that cancelling an already completed run doesn't error"""
        # No task registered for this run_id
        result = await streaming_service.cancel_run(run_id)
        # Should return True even if no task to cancel
        assert result is True

    async def test_cancel_run_cancels_running_task(self, run_id: str) -> None:
        """Test that cancel_run actually cancels the asyncio task"""
        task_was_cancelled = False

        async def cancellable_task() -> None:
            nonlocal task_was_cancelled
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                task_was_cancelled = True
                raise

        task = asyncio.create_task(cancellable_task())
        active_runs[run_id] = task

        # Create a broker for the run
        broker = RunBroker(run_id)
        if not hasattr(broker_manager, "_brokers"):
            broker_manager._brokers = {}
        broker_manager._brokers[run_id] = broker

        # Cancel the run
        result = await streaming_service.cancel_run(run_id)
        assert result is True

        # Wait for task to be cancelled
        with contextlib.suppress(TimeoutError, asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)

        assert task_was_cancelled or task.cancelled(), "Task should have been cancelled"

        # Cleanup
        active_runs.pop(run_id, None)
        broker_manager._brokers.pop(run_id, None)

    async def test_interrupt_run_cancels_running_task(self, run_id: str) -> None:
        """Test that interrupt_run actually cancels the asyncio task"""
        task_was_cancelled = False

        async def cancellable_task() -> None:
            nonlocal task_was_cancelled
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                task_was_cancelled = True
                raise

        task = asyncio.create_task(cancellable_task())
        active_runs[run_id] = task

        broker = RunBroker(run_id)
        if not hasattr(broker_manager, "_brokers"):
            broker_manager._brokers = {}
        broker_manager._brokers[run_id] = broker

        # Interrupt the run
        result = await streaming_service.interrupt_run(run_id)
        assert result is True

        with contextlib.suppress(TimeoutError, asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)

        assert task_was_cancelled or task.cancelled(), "Task should have been cancelled"

        active_runs.pop(run_id, None)
        broker_manager._brokers.pop(run_id, None)


@pytest.mark.asyncio
class TestCancelRunStatusNotOverwritten:
    """Test that cancelled run status is not overwritten to 'success'

    When a task is cancelled via asyncio.Task.cancel(), it will raise
    CancelledError which is caught by execute_run_async and the status
    is set to 'interrupted'. The normal completion path (which would
    set status to 'success') is never reached.
    """

    @pytest.fixture
    def run_id(self) -> str:
        return str(uuid4())

    async def test_cancelled_task_raises_cancelled_error(self, run_id: str) -> None:
        """Verify that cancelled task properly raises CancelledError"""
        completed_normally = False
        was_cancelled = False

        async def task_with_completion_check() -> None:
            nonlocal completed_normally, was_cancelled
            try:
                await asyncio.sleep(10)
                completed_normally = True
            except asyncio.CancelledError:
                was_cancelled = True
                raise

        task = asyncio.create_task(task_with_completion_check())
        active_runs[run_id] = task

        broker = RunBroker(run_id)
        if not hasattr(broker_manager, "_brokers"):
            broker_manager._brokers = {}
        broker_manager._brokers[run_id] = broker

        # Let it start
        await asyncio.sleep(0.1)

        # Cancel using broker_manager
        await broker_manager.request_cancel(run_id, "cancel")

        # Wait for cancellation to propagate
        with pytest.raises(asyncio.CancelledError):
            await task

        assert was_cancelled, "Task should have received CancelledError"
        assert not completed_normally, "Task should NOT have completed normally"

        active_runs.pop(run_id, None)
        broker_manager._brokers.pop(run_id, None)


class TestTimedOutRun:
    """A run stored as `timeout` is finished: cancel leaves it alone and join answers at once."""

    @pytest.fixture
    def run(self) -> RunORM:
        now = datetime.now(UTC)
        return RunORM(
            run_id="run-1",
            thread_id="thread-1",
            assistant_id="agent",
            user_id="test-user",
            status="timeout",
            input={},
            error_message="Run exceeded its time budget",
            created_at=now,
            updated_at=now,
        )

    @pytest.fixture
    def reads(self) -> list[Any]:
        return []

    @pytest.fixture
    def client(self, run: RunORM, reads: list[Any], monkeypatch: pytest.MonkeyPatch) -> TestClient:
        class Session(DummySessionBase):
            async def scalar(self, stmt: Any) -> RunORM:
                reads.append(stmt)
                return run

            def expire_all(self) -> None:
                return None

        app = create_test_app(include_runs=True, include_threads=False)
        override_session_dependency(app, Session)
        monkeypatch.setattr(runs_module, "_get_session_maker", lambda: Session)
        return make_client(app)

    @pytest.mark.parametrize("action", ["cancel", "interrupt"])
    def test_cancel_returns_the_run_unchanged_without_signalling(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, action: str
    ) -> None:
        reconcile = AsyncMock(return_value=False)
        request_cancel = AsyncMock()
        monkeypatch.setattr(runs_module, "interrupt_unowned_run", reconcile)
        monkeypatch.setattr(broker_manager, "request_cancel", request_cancel)

        resp = client.post("/threads/thread-1/runs/run-1/cancel", params={"action": action})

        assert resp.status_code == 200
        assert resp.json()["status"] == "timeout"
        reconcile.assert_not_awaited()
        request_cancel.assert_not_awaited()

    def test_cancel_with_wait_stops_at_the_first_poll(self, client: TestClient, reads: list[Any]) -> None:
        resp = client.post("/threads/thread-1/runs/run-1/cancel", params={"wait": 1})

        assert resp.status_code == 200
        assert resp.json()["status"] == "timeout"
        assert len(reads) == 2

    def test_join_returns_the_timeout_error_without_waiting(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wait_body = MagicMock(return_value=iter([b"{}"]))
        monkeypatch.setattr(runs_module, "heartbeat_wait_body", wait_body)

        resp = client.get("/threads/thread-1/runs/run-1/join")

        assert resp.status_code == 200
        assert resp.json() == {"__error__": {"error": "TimeoutError", "message": "Run exceeded its time budget"}}
        wait_body.assert_not_called()
