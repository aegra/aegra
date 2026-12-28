"""Integration tests for the multitask_strategy field at the HTTP boundary.

Stateful behaviours live in the e2e suite; this asserts the request-validation contract.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import get_session as core_get_session
from aegra_api.services import run_preparation as run_preparation_mod
from aegra_api.settings import settings
from tests.fixtures.clients import create_test_app, make_client
from tests.fixtures.session_fixtures import BasicSession, override_get_session_dep, override_session_dependency
from tests.fixtures.test_helpers import make_assistant, make_run_orm


def _client() -> TestClient:
    app = create_test_app(include_runs=True, include_threads=False)
    override_session_dependency(app, BasicSession)
    return make_client(app)


class TestMultitaskValidation:
    def test_invalid_strategy_returns_422(self) -> None:
        client = _client()

        resp = client.post(
            "/threads/test-thread-123/runs",
            json={"assistant_id": "asst-123", "input": {"messages": []}, "multitask_strategy": "banana"},
        )

        assert resp.status_code == 422

    @pytest.mark.parametrize("strategy", ["reject", "interrupt", "rollback", "enqueue"])
    def test_valid_strategy_passes_validation(self, strategy: str) -> None:
        # A valid enum value must reach the same outcome as omitting the field (never 422);
        # fresh clients keep the two posts independent.
        body = {"assistant_id": "asst-123", "input": {"messages": []}}
        baseline = _client().post("/threads/test-thread-123/runs", json=body)
        resp = _client().post("/threads/test-thread-123/runs", json={**body, "multitask_strategy": strategy})

        assert resp.status_code != 422
        assert resp.status_code == baseline.status_code


class _InterruptedThreadSession(BasicSession):
    """Session whose thread lookup returns a HITL-paused thread owned by the test user."""

    async def scalar(self, _stmt: object) -> object:
        thread = MagicMock()
        thread.status = "interrupted"
        thread.user_id = "test-user"
        return thread


class _PausedThreadThroughGateSession(BasicSession):
    """A HITL-paused thread as each lookup on the way to the admission gate reads it."""

    added: list[object] = []

    async def scalar(self, stmt: object) -> object:
        sql = str(stmt).lower()
        if "from assistant" in sql:
            return make_assistant(assistant_id="asst-123", graph_id="test-graph", user_id="test-user")
        if sql.startswith("select thread.status"):
            return "interrupted"  # the gate's read under the thread lock
        thread = MagicMock()
        thread.status = "interrupted"
        thread.user_id = "test-user"
        return thread

    def add(self, obj: object) -> None:
        type(self).added.append(obj)

    async def execute(self, _stmt: object) -> object:
        return MagicMock()  # the gate's thread lock


class _IdleThreadSession(BasicSession):
    async def scalar(self, _stmt: object) -> object:
        thread = MagicMock()
        thread.status = "idle"
        thread.user_id = "test-user"
        return thread


class TestResumeValidationAtHttpBoundary:
    """The admission-time input-mode gate, exercised through the full route stack."""

    def test_malformed_command_returns_422(self) -> None:
        # {'goto': [0]} cannot map to a LangGraph Command; it must be rejected at
        # admission instead of crashing mid-run (which would corrupt a HITL pause).
        app = create_test_app(include_runs=True, include_threads=False)
        override_session_dependency(app, _InterruptedThreadSession)
        client = make_client(app)

        resp = client.post(
            "/threads/test-thread-123/runs",
            json={"assistant_id": "asst-123", "command": {"goto": [0]}},
        )

        assert resp.status_code == 422
        assert "Invalid command" in resp.json()["detail"]

    def test_fresh_input_on_paused_thread_returns_409_under_reject(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Refused by the admission gate under the thread lock, before any run row is written.
        monkeypatch.setattr(settings.multitask, "MULTITASK_PAUSED_THREAD_POLICY", "reject")
        app = create_test_app(include_runs=True, include_threads=False)
        override_session_dependency(app, _PausedThreadThroughGateSession)
        client = make_client(app)

        with (
            patch.object(run_preparation_mod, "get_langgraph_service") as mock_service,
            patch.object(run_preparation_mod, "update_thread_metadata", new_callable=AsyncMock),
        ):
            mock_service.return_value.list_graphs.return_value = ["test-graph"]
            resp = client.post(
                "/threads/test-thread-123/runs",
                json={"assistant_id": "asst-123", "input": {"messages": []}},
            )

        assert resp.status_code == 409
        assert "resume" in resp.json()["detail"]
        assert _PausedThreadThroughGateSession.added == []

    def test_resume_on_idle_thread_returns_400(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Collapse the settle poll (no DB in integration tests) — idle stays idle.
        monkeypatch.setattr(run_preparation_mod, "_RESUME_SETTLE_INTERVAL_SECONDS", 0)
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=_IdleThreadSession())
        ctx.__aexit__ = AsyncMock(return_value=False)
        monkeypatch.setattr(run_preparation_mod, "_get_session_maker", lambda: MagicMock(return_value=ctx))
        app = create_test_app(include_runs=True, include_threads=False)
        override_session_dependency(app, _IdleThreadSession)
        client = make_client(app)

        resp = client.post(
            "/threads/test-thread-123/runs",
            json={"assistant_id": "asst-123", "command": {"resume": "go"}},
        )

        assert resp.status_code == 400
        assert "not in interrupted state" in resp.json()["detail"]


class _RunRowSession(BasicSession):
    """Session whose run lookup returns one real ORM row (so the response reads its properties)."""

    def __init__(self, run: RunORM) -> None:
        super().__init__()
        self._run = run

    async def scalar(self, _stmt: object) -> object:
        return self._run


class TestRunRecordReportsStrategy:
    def test_get_run_reports_the_admitted_strategy(self) -> None:
        # The SDK's Run type carries multitask_strategy; it is read back from execution_params.
        run = make_run_orm(
            thread_id="test-thread-123",
            assistant_id="asst-123",
            user_id="test-user",
            execution_params={"behavior": {"multitask_strategy": "rollback"}},
        )
        app = create_test_app(include_runs=True, include_threads=False)
        app.dependency_overrides[core_get_session] = override_get_session_dep(lambda: _RunRowSession(run))

        resp = make_client(app).get("/threads/test-thread-123/runs/run-1")

        assert resp.status_code == 200
        assert resp.json()["multitask_strategy"] == "rollback"
