"""Integration tests for threads CRUD operations"""

import secrets
import time
from collections.abc import Iterable
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.types import StateSnapshot
from psycopg import Error as PsycopgError
from sqlalchemy import Select, Update
from sqlalchemy.dialects import postgresql
from sqlalchemy.sql.dml import Delete

from aegra_api.api import threads as threads_module
from aegra_api.core import orm as orm_module
from aegra_api.core.orm import get_session as core_get_session
from aegra_api.settings import settings
from aegra_api.utils.json_path import ExtractPath
from tests.fixtures.clients import create_test_app, make_client
from tests.fixtures.database import (
    DummyScalarResult,
    DummySessionBase,
    apply_thread_metadata_merge,
    override_get_session_dep,
)
from tests.fixtures.session_fixtures import BasicSession, ThreadSession, override_session_dependency
from tests.fixtures.test_helpers import DummyRun, DummyThread


def create_get_graph_mock(return_value=None, side_effect=None):
    """Create a mock for langgraph_service.get_graph that works as an async context manager."""
    mock = MagicMock()

    @asynccontextmanager
    async def async_cm(*args, **kwargs):
        if side_effect:
            raise side_effect
        yield return_value

    mock.side_effect = lambda *args, **kwargs: async_cm(*args, **kwargs)
    return mock


def _thread_row(thread_id="test-thread-123", status="idle", metadata=None, user_id="test-user"):
    """Create a mock thread ORM object"""
    thread = DummyThread(thread_id, status, metadata, user_id)

    # Add ORM-specific attributes
    thread.metadata_json = metadata or {}

    class _Col:
        def __init__(self, name):
            self.name = name

    class _T:
        columns = [
            _Col("thread_id"),
            _Col("status"),
            _Col("metadata"),
            _Col("user_id"),
            _Col("created_at"),
            _Col("updated_at"),
        ]

    thread.__table__ = _T()
    return thread


def _run_row(
    run_id="test-run-123",
    thread_id="test-thread-123",
    status="running",
    user_id="test-user",
):
    """Create a mock run ORM object"""
    return DummyRun(run_id, thread_id, status, user_id)


def _conflicting_app(app: FastAPI, incumbent: Any) -> FastAPI:
    """Wire the app to a session whose INSERT conflicts.

    ``incumbent`` is the row the follow-up read finds, or None to model a row
    that was deleted between the conflict and the read.
    """

    class Session(DummySessionBase):
        async def scalars(self, stmt: Any = None) -> DummyScalarResult:
            # Insert hit a unique constraint, so RETURNING yields nothing.
            return DummyScalarResult()

        async def scalar(self, _stmt: Any) -> Any:
            return incumbent

    app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
    return app


class TestCreateThread:
    """Test POST /threads endpoint"""

    @pytest.fixture
    def client(self) -> TestClient:
        app = create_test_app(include_runs=False, include_threads=True)
        override_session_dependency(app, BasicSession)
        return make_client(app)

    def test_create_thread_basic(self, client):
        """Test creating a thread with basic metadata"""
        resp = client.post(
            "/threads",
            json={"metadata": {"purpose": "testing"}, "initial_state": None},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "thread_id" in data
        assert data["status"] == "idle"
        assert data["metadata"]["purpose"] == "testing"
        assert data["metadata"]["owner"] == "test-user"
        assert data["metadata"]["assistant_id"] is None
        assert data["metadata"]["graph_id"] is None
        assert data["metadata"]["thread_name"] == ""

    def test_create_thread_with_name(self, client):
        """Test creating a thread with thread name in metadata"""
        resp = client.post(
            "/threads",
            json={"metadata": {"thread_name": "Test Thread"}, "initial_state": None},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "thread_id" in data
        assert data["status"] == "idle"
        assert data["metadata"]["thread_name"] == "Test Thread"

    def test_create_thread_preserves_graph_id_from_metadata(self, client):
        """Test that client-provided graph_id in metadata is preserved (fixes #254)."""
        resp = client.post(
            "/threads",
            json={"metadata": {"graph_id": "agent"}},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["metadata"]["graph_id"] == "agent"

    def test_create_thread_does_not_normalize_camel_case_graph_id(self, client):
        """Thread metadata should stay server-canonical; JS SDK already sends snake_case on the wire."""
        resp = client.post(
            "/threads",
            json={"metadata": {"graphId": "agent"}},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["metadata"]["graph_id"] is None
        assert data["metadata"]["graphId"] == "agent"

    def test_create_thread_snake_case_graph_id_takes_precedence(self, client):
        """Canonical graph_id is preserved even if an unrelated camelCase key is also present."""
        resp = client.post(
            "/threads",
            json={"metadata": {"graph_id": "snake", "graphId": "camel"}},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["metadata"]["graph_id"] == "snake"
        assert data["metadata"]["graphId"] == "camel"

    def test_create_thread_empty_request(self, client):
        """Test creating a thread with empty request body"""
        resp = client.post("/threads", json={})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "idle"
        assert "owner" in data["metadata"]

    def test_create_thread_with_complex_metadata(self, client):
        """Test creating a thread with complex nested metadata"""
        resp = client.post(
            "/threads",
            json={
                "metadata": {
                    "tags": ["urgent", "production"],
                    "context": {"user_type": "premium", "tier": 3},
                }
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["metadata"]["tags"] == ["urgent", "production"]
        assert data["metadata"]["context"]["tier"] == 3

    def test_create_thread_with_custom_id(self, client):
        """Test creating a thread with a client-provided threadId"""
        custom_id = "my-custom-thread-id"
        resp = client.post("/threads", json={"threadId": custom_id})
        assert resp.status_code == 200
        data = resp.json()
        assert data["thread_id"] == custom_id

    def test_create_thread_with_custom_id_snake_case(self, client):
        """Test creating a thread with thread_id (snake_case) also works"""
        custom_id = "my-snake-case-thread-id"
        resp = client.post("/threads", json={"thread_id": custom_id})
        assert resp.status_code == 200
        data = resp.json()
        assert data["thread_id"] == custom_id

    def test_create_thread_rejects_oversized_random_id(self, client: TestClient) -> None:
        """Oversized ids 422 at validation; they must not reach Postgres btree."""
        resp = client.post("/threads", json={"thread_id": secrets.token_hex(2500)})
        assert resp.status_code == 422
        assert "thread_id" in resp.text

    def test_create_thread_rejects_empty_id(self, client: TestClient) -> None:
        resp = client.post("/threads", json={"thread_id": ""})
        assert resp.status_code == 422
        assert "thread_id" in resp.text

    def test_create_thread_rejects_blank_id(self, client: TestClient) -> None:
        resp = client.post("/threads", json={"thread_id": "   "})
        assert resp.status_code == 422
        assert "thread_id" in resp.text

    def test_create_thread_accepts_uuid(self, client: TestClient) -> None:
        thread_id = str(uuid4())
        resp = client.post("/threads", json={"thread_id": thread_id})
        assert resp.status_code == 200
        assert resp.json()["thread_id"] == thread_id

    def test_create_thread_omitted_id_still_200(self, client: TestClient) -> None:
        resp = client.post("/threads", json={})
        assert resp.status_code == 200
        assert resp.json()["thread_id"]

    def test_create_thread_if_exists_do_nothing(self):
        """Test ifExists='do_nothing' returns existing thread"""
        app = create_test_app(include_runs=False, include_threads=True)

        existing_thread = _thread_row("existing-thread-id", metadata={"original": True})
        client = make_client(_conflicting_app(app, existing_thread))

        # Try to create with same ID and ifExists='do_nothing'
        resp = client.post(
            "/threads",
            json={"threadId": "existing-thread-id", "ifExists": "do_nothing"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["thread_id"] == "existing-thread-id"
        # Should return the existing thread's metadata
        assert data["metadata"].get("original") is True

    def test_create_thread_if_exists_raise(self):
        """Test ifExists='raise' (default) returns 409 on duplicate"""
        app = create_test_app(include_runs=False, include_threads=True)

        existing_thread = _thread_row("conflict-thread-id")
        client = make_client(_conflicting_app(app, existing_thread))

        # Try to create with same ID (default ifExists='raise')
        resp = client.post("/threads", json={"threadId": "conflict-thread-id"})
        assert resp.status_code == 409
        assert "already exists" in resp.json()["detail"]

    def test_create_thread_if_exists_raise_explicit(self):
        """Test explicit ifExists='raise' returns 409 on duplicate"""
        app = create_test_app(include_runs=False, include_threads=True)

        existing_thread = _thread_row("conflict-thread-id")
        client = make_client(_conflicting_app(app, existing_thread))

        # Explicitly set ifExists='raise'
        resp = client.post(
            "/threads",
            json={"threadId": "conflict-thread-id", "ifExists": "raise"},
        )
        assert resp.status_code == 409
        assert "already exists" in resp.json()["detail"]

    def test_create_thread_insert_is_atomic(self) -> None:
        """Creation must arbitrate on thread_pkey, not on a preceding SELECT.

        A SELECT-then-INSERT lets two concurrent creates for one thread_id both
        miss the SELECT and then collide on the primary key, and the loser's
        UniqueViolationError surfaces as a 500 instead of honouring ifExists.
        """
        app = create_test_app(include_runs=False, include_threads=True)

        statements: list[Any] = []

        class Session(DummySessionBase):
            async def scalars(self, stmt: Any = None) -> DummyScalarResult:
                statements.append(stmt)
                return await super().scalars(stmt)

            async def scalar(self, stmt: Any) -> Any:
                statements.append(stmt)
                return None

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = make_client(app)

        resp = client.post("/threads", json={"threadId": "atomic-thread-id"})
        assert resp.status_code == 200

        # The insert is the first statement issued, and it is conflict-tolerant.
        assert statements, "create_thread issued no statements"
        sql = str(statements[0].compile(dialect=postgresql.dialect()))
        assert "INSERT INTO thread" in sql
        assert "ON CONFLICT (thread_id) DO NOTHING" in sql
        assert "RETURNING" in sql

    def test_create_thread_wide_metadata_at_depth_cap_logs_one_warning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Values nested past the JSONB strip cap log one summary line per bind, not one per value."""
        app = create_test_app(include_runs=False, include_threads=True)
        dialect = postgresql.dialect()

        class Session(DummySessionBase):
            async def scalars(self, stmt: Any = None) -> DummyScalarResult:
                # Run the column bind processors the driver would run on execute.
                for bind in stmt.compile(dialect=dialect).bind_names:
                    processor = bind.type.bind_processor(dialect)
                    if processor is not None:
                        processor(bind.effective_value)
                return await super().scalars(stmt)

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        # The response serializer has its own depth limit; this test covers the write path.
        client = TestClient(app, raise_server_exceptions=False)
        warnings: list[tuple[str, dict[str, Any]]] = []
        monkeypatch.setattr(orm_module._logger, "warning", lambda event, **kw: warnings.append((event, kw)))
        width = 100_000
        body = '{"metadata":{"a":' + "[" * 199 + ",".join(["0"] * width) + "]" * 199 + "}}"

        start = time.perf_counter()
        resp = client.post("/threads", content=body, headers={"Content-Type": "application/json"})
        elapsed = time.perf_counter() - start

        assert resp.status_code != 422
        assert warnings == [("jsonb_strip_depth_exceeded", {"max_depth": 200, "values": width})]
        assert elapsed < 10

    def test_create_thread_conflict_with_other_owner_conflicts(self) -> None:
        """thread_pkey is global while the read is scoped, so the ID can be taken
        by another owner. That used to be a permanent 500; it is now a 409, and
        the other owner's thread is never adopted.
        """
        app = create_test_app(include_runs=False, include_threads=True)
        client = make_client(_conflicting_app(app, None))

        resp = client.post(
            "/threads",
            json={"threadId": "foreign-thread-id", "ifExists": "do_nothing"},
        )
        assert resp.status_code == 409
        assert "already exists" in resp.json()["detail"]


class TestListThreads:
    """Test GET /threads endpoint"""

    def test_list_threads_with_results(self):
        """Test listing threads when user has threads"""
        app = create_test_app(include_runs=False, include_threads=True)

        threads = [
            _thread_row("thread-1", metadata={"name": "First"}),
            _thread_row("thread-2", metadata={"name": "Second"}),
            _thread_row("thread-3", metadata={"name": "Third"}),
        ]

        class Session(DummySessionBase):
            async def scalars(self, _stmt):
                class Result:
                    def all(self):
                        return threads

                return Result()

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = make_client(app)

        resp = client.get("/threads")
        assert resp.status_code == 200
        data = resp.json()
        assert "threads" in data
        assert "total" in data
        assert data["total"] == 3
        assert len(data["threads"]) == 3

    def test_list_threads_empty(self):
        """Test listing threads when user has no threads"""
        app = create_test_app(include_runs=False, include_threads=True)

        class Session(DummySessionBase):
            async def scalars(self, _stmt):
                class Result:
                    def all(self):
                        return []

                return Result()

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = make_client(app)

        resp = client.get("/threads")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["threads"] == []


class TestGetThread:
    """Test GET /threads/{thread_id} endpoint"""

    def test_get_thread_success(self):
        """Test getting an existing thread"""
        app = create_test_app(include_runs=False, include_threads=True)

        thread = _thread_row("test-123", metadata={"purpose": "testing"})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = make_client(app)

        resp = client.get("/threads/test-123")
        assert resp.status_code == 200
        data = resp.json()
        assert data["thread_id"] == "test-123"
        assert data["metadata"]["purpose"] == "testing"

    def test_get_thread_not_found(self):
        """Test getting a non-existent thread"""
        app = create_test_app(include_runs=False, include_threads=True)

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return None

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = make_client(app)

        resp = client.get("/threads/nonexistent")
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"]


class TestDeleteThread:
    """Test DELETE /threads/{thread_id} endpoint"""

    @pytest.fixture
    def mock_checkpointer(self, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
        """Stub the checkpointer — db_manager is never initialized in tests."""
        checkpointer = AsyncMock()
        db = MagicMock()
        db.get_checkpointer.return_value = checkpointer
        monkeypatch.setattr(threads_module, "db_manager", db)
        return checkpointer

    def test_delete_thread_not_found(self):
        """Test deleting a non-existent thread"""
        app = create_test_app(include_runs=False, include_threads=True)

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return None

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = make_client(app)

        resp = client.delete("/threads/nonexistent")
        assert resp.status_code == 404

    def test_delete_thread_not_found_skips_checkpointer(self, mock_checkpointer: AsyncMock) -> None:
        """The 404 path never touches the checkpoint backend."""
        app = create_test_app(include_runs=False, include_threads=True)

        class Session(DummySessionBase):
            async def scalar(self, _stmt: object) -> None:
                return None

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = make_client(app)

        resp = client.delete("/threads/nonexistent")
        assert resp.status_code == 404
        mock_checkpointer.adelete_thread.assert_not_called()

    def test_delete_thread_no_active_runs(self, mock_checkpointer: AsyncMock) -> None:
        """Test deleting a thread with no active runs"""
        app = create_test_app(include_runs=False, include_threads=True)

        thread = _thread_row("test-123")

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

            async def scalars(self, _stmt):
                class Result:
                    def all(self):
                        return []

                return Result()

            async def delete(self, obj):
                pass

            async def commit(self):
                pass

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = make_client(app)

        resp = client.delete("/threads/test-123")
        assert resp.status_code == 200
        assert resp.json()["status"] == "deleted"

    def test_delete_thread_deletes_backend_checkpoints(self, mock_checkpointer: AsyncMock) -> None:
        """Deleting a thread also deletes its checkpoint history."""
        app = create_test_app(include_runs=False, include_threads=True)

        thread = _thread_row("test-123")

        class Session(DummySessionBase):
            async def scalar(self, _stmt: object) -> object:
                return thread

            async def delete(self, obj: object) -> None:
                pass

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = make_client(app)

        resp = client.delete("/threads/test-123")
        assert resp.status_code == 200
        mock_checkpointer.adelete_thread.assert_awaited_once_with("test-123")

    def test_delete_thread_returns_500_and_keeps_row_when_checkpoint_delete_fails(
        self, mock_checkpointer: AsyncMock
    ) -> None:
        """Checkpoint-delete failure propagates; the thread row is not committed.

        Deleting the row anyway would orphan the checkpoints — the exact bug
        this endpoint change fixes. A 500 leaves the delete retryable.
        """
        app = create_test_app(include_runs=False, include_threads=True)

        thread = _thread_row("test-123")
        deleted: list[object] = []
        committed: list[bool] = []

        class Session(DummySessionBase):
            async def scalar(self, _stmt: object) -> object:
                return thread

            async def delete(self, obj: object) -> None:
                deleted.append(obj)

            async def commit(self) -> None:
                committed.append(True)

        mock_checkpointer.adelete_thread.side_effect = PsycopgError("checkpoint backend down")

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = TestClient(app, raise_server_exceptions=False)

        resp = client.delete("/threads/test-123")
        assert resp.status_code == 500
        mock_checkpointer.adelete_thread.assert_awaited_once_with("test-123")
        assert deleted == []
        assert committed == []


class TestSearchThreads:
    """Test POST /threads/search endpoint"""

    @pytest.fixture
    def client(self) -> TestClient:
        app = create_test_app(include_runs=False, include_threads=True)

        threads = [
            _thread_row("thread-1", status="idle", metadata={"env": "prod", "team": "alpha"}),
            _thread_row("thread-2", status="busy", metadata={"env": "dev", "team": "beta"}),
            _thread_row("thread-3", status="idle", metadata={"env": "prod", "team": "beta"}),
        ]

        from tests.fixtures.session_fixtures import ThreadSession

        override_session_dependency(app, ThreadSession, threads=threads)
        return make_client(app)

    def test_search_threads_no_filters(self, client):
        """Test searching without any filters"""
        resp = client.post("/threads/search", json={})
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) == 3

    @pytest.mark.parametrize("field", ["config", "context", "user_id"])
    def test_search_rejects_select_fields_aegra_does_not_return(self, client: TestClient, field: str) -> None:
        resp = client.post("/threads/search", json={"select": ["thread_id", field]})

        assert resp.status_code == 422
        [error] = resp.json()["detail"]
        assert error["loc"] == ["body", "select", 1]

    def test_search_threads_with_status(self, client):
        """Test searching with status filter"""
        resp = client.post("/threads/search", json={"status": "idle"})
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)

    def test_search_threads_with_metadata(self, client):
        """Test searching with metadata filter"""
        resp = client.post(
            "/threads/search",
            json={"metadata": {"env": "prod"}},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)

    def test_search_threads_with_pagination(self, client):
        """Test searching with offset and limit"""
        resp = client.post(
            "/threads/search",
            json={"offset": 0, "limit": 2},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)

    def test_search_threads_combined_filters(self, client):
        """Test searching with multiple filters combined"""
        resp = client.post(
            "/threads/search",
            json={
                "status": "idle",
                "metadata": {"env": "prod"},
                "offset": 0,
                "limit": 10,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)

    def test_search_accepts_order_by_asc(self, client):
        """order_by='created_at ASC' is accepted without error."""
        resp = client.post("/threads/search", json={"order_by": "created_at ASC"})
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_search_malformed_order_by_does_not_500(self, client):
        """Malformed order_by falls back to default and returns 200."""
        for bad in ["password; DROP TABLE", "nonexistent_col", ""]:
            resp = client.post("/threads/search", json={"order_by": bad})
            assert resp.status_code == 200, f"order_by={bad!r} raised {resp.status_code}"

    def test_search_accepts_sdk_sort_shape(self, client):
        """SDK-style sort_by/sort_order is accepted."""
        resp = client.post(
            "/threads/search",
            json={"sort_by": "updated_at", "sort_order": "asc"},
        )
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_search_sdk_state_updated_at_returns_422(self, client):
        """sort_by='state_updated_at' is in the SDK's literal but not in our schema → 422."""
        resp = client.post(
            "/threads/search",
            json={"sort_by": "state_updated_at", "sort_order": "desc"},
        )
        assert resp.status_code == 422
        assert "sort_by" in resp.text

    def test_search_invalid_sort_by_returns_422(self, client):
        """Unknown sort_by is rejected at the model layer, regardless of order_by.

        Regression: pre-fix code silently fell back to created_at DESC when
        sort_by was invalid, dropping a valid order_by alongside it.
        """
        resp = client.post(
            "/threads/search",
            json={"sort_by": "definitely_not_a_column", "order_by": "updated_at ASC"},
        )
        assert resp.status_code == 422
        assert "sort_by" in resp.text

    def test_search_rejects_invalid_sort_order(self, client):
        """sort_order is a Literal['asc','desc']; other values are rejected by Pydantic."""
        resp = client.post(
            "/threads/search",
            json={"sort_by": "created_at", "sort_order": "sideways"},
        )
        assert resp.status_code == 422

    def test_search_accepts_bool_metadata_filter(self, client):
        """metadata={'active': True} is accepted end-to-end (real matching verified in E2E)."""
        resp = client.post("/threads/search", json={"metadata": {"active": True}})
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_search_accepts_limit_500(self, client: TestClient) -> None:
        """LangGraph SDK clients page with limit=500; must not 422."""
        resp = client.post("/threads/search", json={"limit": 500})
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_search_accepts_limit_at_cap(self, client: TestClient) -> None:
        resp = client.post("/threads/search", json={"limit": settings.app.MAX_SEARCH_LIMIT})
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_search_accepts_null_limit(self, client: TestClient) -> None:
        resp = client.post("/threads/search", json={"limit": None})
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_search_omitted_limit_honors_cap_below_default(
        self: "TestSearchThreads", monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.app, "MAX_SEARCH_LIMIT", 10)
        captured: list[int | None] = []
        app = create_test_app(include_runs=False, include_threads=True)
        threads = [_thread_row("thread-1")]

        class Session(ThreadSession):
            async def scalars(self: "Session", stmt: Any = None) -> Any:
                if stmt is not None and hasattr(stmt, "_limit"):
                    captured.append(stmt._limit)
                return await super().scalars(stmt)

        override_session_dependency(app, Session, threads=threads)
        client = make_client(app)
        resp = client.post("/threads/search", json={})
        assert resp.status_code == 200
        assert captured == [10]

    def test_search_null_limit_honors_cap_below_default(
        self: "TestSearchThreads", monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.app, "MAX_SEARCH_LIMIT", 10)
        captured: list[int | None] = []
        app = create_test_app(include_runs=False, include_threads=True)
        threads = [_thread_row("thread-1")]

        class Session(ThreadSession):
            async def scalars(self: "Session", stmt: Any = None) -> Any:
                if stmt is not None and hasattr(stmt, "_limit"):
                    captured.append(stmt._limit)
                return await super().scalars(stmt)

        override_session_dependency(app, Session, threads=threads)
        client = make_client(app)
        resp = client.post("/threads/search", json={"limit": None})
        assert resp.status_code == 200
        assert captured == [10]

    def test_search_returns_422_when_limit_exceeds_cap(self, client: TestClient) -> None:
        """limit above MAX_SEARCH_LIMIT is rejected at the request model."""
        cap = settings.app.MAX_SEARCH_LIMIT
        resp = client.post("/threads/search", json={"limit": cap + 1})
        assert resp.status_code == 422
        detail = resp.json()["detail"]
        assert any(
            error.get("loc") == ["body", "limit"]
            and error.get("type") == "less_than_equal"
            and error.get("ctx", {}).get("le") == cap
            for error in detail
        )

    @pytest.mark.parametrize("limit", [0, -1])
    def test_search_returns_422_when_limit_is_zero_or_negative(self, client: TestClient, limit: int) -> None:
        resp = client.post("/threads/search", json={"limit": limit})
        assert resp.status_code == 422
        assert "limit" in resp.text

    @pytest.mark.parametrize("limit", ["abc", [], {}, 20.5])
    def test_search_returns_422_when_limit_is_not_an_integer(self, client: TestClient, limit: object) -> None:
        resp = client.post("/threads/search", json={"limit": limit})
        assert resp.status_code == 422
        assert "limit" in resp.text


class TestThreadGetState:
    """Test GET /threads/{thread_id}/state endpoint"""

    def test_get_latest_state_thread_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Thread lookup should 404 when record is missing."""
        app = create_test_app(include_runs=False, include_threads=True)

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return None

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        resp = client.get("/threads/missing/state")
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()

    def test_get_latest_state_no_graph_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Threads without graph metadata should return empty state."""
        app = create_test_app(include_runs=False, include_threads=True)

        thread = _thread_row("test-123", metadata={})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        resp = client.get("/threads/test-123/state")
        assert resp.status_code == 200
        state = resp.json()
        assert "values" in state
        assert "checkpoint" in state
        assert state["checkpoint"]["checkpoint_id"] is None

    def test_get_latest_state_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test getting latest state successfully."""
        app = create_test_app(include_runs=False, include_threads=True)
        thread = _thread_row("test-123", metadata={"graph_id": "test-graph"})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        # Mock langgraph service and agent
        mock_agent = AsyncMock()

        mock_snapshot = Mock(spec=StateSnapshot)
        mock_snapshot.values = {"messages": ["hello"]}
        mock_snapshot.next = []
        mock_snapshot.tasks = []
        mock_snapshot.interrupts = []
        mock_snapshot.metadata = {}
        mock_snapshot.config = {"configurable": {"checkpoint_id": "cp-1"}}
        mock_snapshot.created_at = "2024-01-01T00:00:00Z"
        mock_snapshot.parent_config = None
        mock_agent.aget_state.return_value = mock_snapshot
        mock_agent.with_config = Mock(return_value=mock_agent)

        with patch("aegra_api.services.langgraph_service.get_langgraph_service") as mock_get_service:
            mock_service = mock_get_service.return_value
            mock_service.get_graph = create_get_graph_mock(return_value=mock_agent)

            resp = client.get("/threads/test-123/state")
            assert resp.status_code == 200
            state = resp.json()
            assert state["values"]["messages"] == ["hello"]
            assert state["checkpoint"]["checkpoint_id"] == "cp-1"


class TestThreadUpdateState:
    """Test POST /threads/{thread_id}/state endpoint"""

    def test_update_state_as_get(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test POST without values behaves like GET."""
        app = create_test_app(include_runs=False, include_threads=True)
        thread = _thread_row("test-123", metadata={"graph_id": "test-graph"})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        mock_agent = AsyncMock()

        mock_snapshot = Mock(spec=StateSnapshot)
        mock_snapshot.values = {"key": "val"}
        mock_snapshot.next = []
        mock_snapshot.tasks = []
        mock_snapshot.interrupts = []
        mock_snapshot.metadata = {}
        mock_snapshot.config = {"configurable": {"checkpoint_id": "cp-1"}}
        mock_snapshot.created_at = "2024-01-01T00:00:00Z"
        mock_snapshot.parent_config = None
        mock_agent.aget_state.return_value = mock_snapshot
        mock_agent.with_config = Mock(return_value=mock_agent)

        with patch("aegra_api.services.langgraph_service.get_langgraph_service") as mock_get_service:
            mock_service = mock_get_service.return_value
            mock_service.get_graph = create_get_graph_mock(return_value=mock_agent)

            # POST with empty body or no values
            resp = client.post("/threads/test-123/state", json={})
            assert resp.status_code == 200
            state = resp.json()
            assert state["values"]["key"] == "val"

    def test_update_state_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test updating state successfully."""
        app = create_test_app(include_runs=False, include_threads=True)
        thread = _thread_row("test-123", metadata={"graph_id": "test-graph"})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        mock_agent = AsyncMock()
        # aupdate_state returns the new config
        mock_agent.aupdate_state.return_value = {"configurable": {"checkpoint_id": "new-cp", "checkpoint_ns": ""}}

        mock_agent.with_config = Mock(return_value=mock_agent)
        mock_agent.with_config.return_value = mock_agent

        with patch("aegra_api.services.langgraph_service.get_langgraph_service") as mock_get_service:
            mock_service = mock_get_service.return_value
            mock_service.get_graph = create_get_graph_mock(return_value=mock_agent)

            resp = client.post(
                "/threads/test-123/state",
                json={"values": {"foo": "bar"}, "checkpoint_id": "old-cp"},
            )
            assert resp.status_code == 200
            result = resp.json()
            assert result["checkpoint"]["checkpoint_id"] == "new-cp"

            # Verify aupdate_state called correctly
            mock_agent.aupdate_state.assert_called_once()
            call_args = mock_agent.aupdate_state.call_args
            assert call_args[0][1] == {"foo": "bar"}  # values

    def test_update_state_no_graph(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test updating state when thread has no graph."""
        app = create_test_app(include_runs=False, include_threads=True)
        thread = _thread_row("test-123", metadata={})  # No graph_id

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        resp = client.post(
            "/threads/test-123/state",
            json={"values": {"foo": "bar"}},
        )
        assert resp.status_code == 400
        assert "no associated graph" in resp.json()["detail"]

    def test_update_state_copy_checkpoint_with_as_node(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """values=None + as_node must create a copy checkpoint via aupdate_state.

        Regression test: LangGraph Studio posts {"values": null,
        "as_node": "__copy__", "checkpoint_id": X} to anchor a "Re-run
        from here" fork at checkpoint X. Previously the handler short-
        circuited to get_thread_state whenever values was None, so no
        new checkpoint was created and subsequent runs forked from the
        thread's latest checkpoint instead of X.
        """
        app = create_test_app(include_runs=False, include_threads=True)
        thread = _thread_row("test-123", metadata={"graph_id": "test-graph"})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        mock_agent = AsyncMock()
        mock_agent.aupdate_state.return_value = {"configurable": {"checkpoint_id": "copy-cp", "checkpoint_ns": ""}}
        mock_agent.with_config = Mock(return_value=mock_agent)

        with patch("aegra_api.services.langgraph_service.get_langgraph_service") as mock_get_service:
            mock_service = mock_get_service.return_value
            mock_service.get_graph = create_get_graph_mock(return_value=mock_agent)

            resp = client.post(
                "/threads/test-123/state",
                json={
                    "values": None,
                    "as_node": "__copy__",
                    "checkpoint_id": "original-cp",
                },
            )

            assert resp.status_code == 200
            result = resp.json()
            assert result["checkpoint"]["checkpoint_id"] == "copy-cp"

            # aupdate_state must be invoked with the Studio-supplied checkpoint_id
            # so the copy is anchored to the correct parent.
            mock_agent.aupdate_state.assert_called_once()
            cfg, values, *_ = mock_agent.aupdate_state.call_args[0]
            assert values is None
            assert cfg["configurable"]["checkpoint_id"] == "original-cp"
            assert mock_agent.aupdate_state.call_args[1]["as_node"] == "__copy__"

    def test_update_state_body_checkpoint_id_routes_to_update_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Body-only checkpoint_id must flow to aupdate_state, not the GET shim
        which reads query params and would silently drop the body field."""
        app = create_test_app(include_runs=False, include_threads=True)
        thread = _thread_row("test-123", metadata={"graph_id": "test-graph"})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        mock_agent = AsyncMock()
        mock_agent.aupdate_state.return_value = {"configurable": {"checkpoint_id": "new-cp", "checkpoint_ns": ""}}
        mock_agent.with_config = Mock(return_value=mock_agent)

        with patch("aegra_api.services.langgraph_service.get_langgraph_service") as mock_get_service:
            mock_service = mock_get_service.return_value
            mock_service.get_graph = create_get_graph_mock(return_value=mock_agent)

            resp = client.post(
                "/threads/test-123/state",
                json={"values": None, "as_node": None, "checkpoint_id": "body-cp"},
            )

            assert resp.status_code == 200
            mock_agent.aupdate_state.assert_called_once()
            cfg, values, *_ = mock_agent.aupdate_state.call_args[0]
            assert values is None
            assert cfg["configurable"]["checkpoint_id"] == "body-cp"

    def test_update_state_body_checkpoint_dict_routes_to_update_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Mirror of the checkpoint_id case for the `checkpoint` dict variant
        so neither half of the gate condition can regress silently."""
        app = create_test_app(include_runs=False, include_threads=True)
        thread = _thread_row("test-123", metadata={"graph_id": "test-graph"})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        mock_agent = AsyncMock()
        mock_agent.aupdate_state.return_value = {"configurable": {"checkpoint_id": "new-cp", "checkpoint_ns": ""}}
        mock_agent.with_config = Mock(return_value=mock_agent)

        with patch("aegra_api.services.langgraph_service.get_langgraph_service") as mock_get_service:
            mock_service = mock_get_service.return_value
            mock_service.get_graph = create_get_graph_mock(return_value=mock_agent)

            resp = client.post(
                "/threads/test-123/state",
                json={
                    "values": None,
                    "as_node": None,
                    "checkpoint": {"checkpoint_id": "body-cp", "checkpoint_ns": ""},
                },
            )

            assert resp.status_code == 200
            mock_agent.aupdate_state.assert_called_once()
            cfg, values, *_ = mock_agent.aupdate_state.call_args[0]
            assert values is None
            assert cfg["configurable"]["checkpoint_id"] == "body-cp"

    def test_update_state_checkpoint_cannot_replace_server_owned_keys(self, monkeypatch: pytest.MonkeyPatch) -> None:
        app = create_test_app(include_runs=False, include_threads=True)
        thread = _thread_row("test-123", metadata={"graph_id": "test-graph"})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        mock_agent = AsyncMock()
        mock_agent.aupdate_state.return_value = {"configurable": {"checkpoint_id": "new-cp", "checkpoint_ns": ""}}
        mock_agent.with_config = Mock(return_value=mock_agent)
        spoofed = {
            "checkpoint_id": "body-cp",
            "thread_id": "victim-thread",
            "user_id": "victim",
            "langgraph_auth_user": {"identity": "victim", "permissions": ["admin"]},
            "tenant_id": "victim",
        }

        with patch("aegra_api.services.langgraph_service.get_langgraph_service") as mock_get_service:
            mock_get_service.return_value.get_graph = create_get_graph_mock(return_value=mock_agent)
            resp = client.post("/threads/test-123/state", json={"values": {"a": 1}, "checkpoint": spoofed})

        assert resp.status_code == 200, resp.text
        configurable = mock_agent.aupdate_state.call_args[0][0]["configurable"]
        assert configurable["thread_id"] == "test-123"
        assert configurable["checkpoint_id"] == "body-cp"
        assert configurable["user_id"] == "test-user"
        assert configurable["langgraph_auth_user"].identity == "test-user"
        assert "tenant_id" not in configurable


class TestThreadStateCheckpoint:
    """Test GET /threads/{thread_id}/state/{checkpoint_id} endpoint"""

    def test_get_state_thread_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test getting state when thread doesn't exist"""
        app = create_test_app(include_runs=False, include_threads=True)

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return None

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        resp = client.get("/threads/nonexistent/state/checkpoint-1")
        assert resp.status_code == 404

    def test_get_state_no_graph_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test getting state when thread has no associated graph"""
        app = create_test_app(include_runs=False, include_threads=True)

        thread = _thread_row("test-123", metadata={})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        resp = client.get("/threads/test-123/state/checkpoint-1")
        assert resp.status_code == 404
        assert "no associated graph" in resp.json()["detail"]

    def test_get_state_with_subgraphs_param(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test getting state with subgraphs query parameter"""
        app = create_test_app(include_runs=False, include_threads=True)

        thread = _thread_row("test-123", metadata={})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        # Should fail because no graph_id, but tests that param is accepted
        resp = client.get("/threads/test-123/state/checkpoint-1?subgraphs=true")
        assert resp.status_code == 404

    def test_get_state_at_checkpoint_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test getting state at specific checkpoint."""
        app = create_test_app(include_runs=False, include_threads=True)
        thread = _thread_row("test-123", metadata={"graph_id": "test-graph"})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        mock_agent = AsyncMock()

        mock_snapshot = Mock(spec=StateSnapshot)
        mock_snapshot.values = {"foo": "bar"}
        mock_snapshot.next = []
        mock_snapshot.tasks = []
        mock_snapshot.interrupts = []
        mock_snapshot.metadata = {}
        mock_snapshot.config = {"configurable": {"checkpoint_id": "cp-target"}}
        mock_snapshot.created_at = "2024-01-01T00:00:00Z"
        mock_snapshot.parent_config = None
        mock_agent.aget_state.return_value = mock_snapshot
        mock_agent.with_config = Mock(return_value=mock_agent)

        with patch("aegra_api.services.langgraph_service.get_langgraph_service") as mock_get_service:
            mock_service = mock_get_service.return_value
            mock_service.get_graph = create_get_graph_mock(return_value=mock_agent)

            resp = client.get("/threads/test-123/state/cp-target")
            assert resp.status_code == 200
            state = resp.json()
            assert state["checkpoint"]["checkpoint_id"] == "cp-target"
            assert state["values"]["foo"] == "bar"


class TestThreadStateCheckpointPost:
    """Test POST /threads/{thread_id}/state/checkpoint endpoint"""

    def test_post_checkpoint_thread_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test POST checkpoint when thread doesn't exist"""
        app = create_test_app(include_runs=False, include_threads=True)

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return None

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        resp = client.post(
            "/threads/nonexistent/state/checkpoint",
            json={"checkpoint": {"checkpoint_id": "cp-1"}, "subgraphs": False},
        )
        assert resp.status_code == 404

    def test_post_checkpoint_no_graph_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test POST checkpoint when thread has no graph"""
        app = create_test_app(include_runs=False, include_threads=True)

        thread = _thread_row("test-123", metadata={})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        resp = client.post(
            "/threads/test-123/state/checkpoint",
            json={"checkpoint": {"checkpoint_id": "cp-1"}, "subgraphs": True},
        )
        assert resp.status_code == 404

    def test_post_checkpoint_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test POST checkpoint success."""
        app = create_test_app(include_runs=False, include_threads=True)
        thread = _thread_row("test-123", metadata={"graph_id": "test-graph"})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        client = make_client(app)

        mock_agent = AsyncMock()

        mock_snapshot = Mock(spec=StateSnapshot)
        mock_snapshot.values = {"foo": "bar"}
        mock_snapshot.next = []
        mock_snapshot.tasks = []
        mock_snapshot.interrupts = []
        mock_snapshot.metadata = {}
        mock_snapshot.config = {"configurable": {"checkpoint_id": "cp-post"}}
        mock_snapshot.created_at = "2024-01-01T00:00:00Z"
        mock_snapshot.parent_config = None
        mock_agent.aget_state.return_value = mock_snapshot
        mock_agent.with_config = Mock(return_value=mock_agent)

        with patch("aegra_api.services.langgraph_service.get_langgraph_service") as mock_get_service:
            mock_service = mock_get_service.return_value
            mock_service.get_graph = create_get_graph_mock(return_value=mock_agent)

            resp = client.post(
                "/threads/test-123/state/checkpoint",
                json={"checkpoint": {"checkpoint_id": "cp-post"}},
            )
            assert resp.status_code == 200
            state = resp.json()
            assert state["checkpoint"]["checkpoint_id"] == "cp-post"


class TestUpdateThread:
    """Test PATCH /threads/{thread_id} endpoint"""

    def test_update_thread_metadata_merge(self):
        """Test that new metadata is merged with existing metadata (not replaced)"""
        app = create_test_app(include_runs=False, include_threads=True)

        # 1. Setup: the thread already has some data (e.g., system data)
        initial_metadata = {
            "graph_id": "test-graph-v1",
            "assistant_id": "asst-123",
            "existing_user_field": "do-not-touch",
        }
        thread = _thread_row("thread-update-1", metadata=initial_metadata)

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

            async def execute(self, stmt: Update, *args: Any, **kwargs: Any) -> Mock:
                # The merge happens in the database; stand in for it.
                apply_thread_metadata_merge(stmt, thread)
                return Mock(scalar_one_or_none=Mock(return_value=thread.thread_id))

            async def commit(self):
                pass

            async def refresh(self, obj):
                pass

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = make_client(app)

        # 2. Action: update the thread name and add a new field
        patch_payload = {"metadata": {"thread_name": "My New Thread Name", "custom_tag": "important"}}

        resp = client.patch("/threads/thread-update-1", json=patch_payload)

        # 3. Verification
        assert resp.status_code == 200
        data = resp.json()

        # Verify that new fields were added
        assert data["metadata"]["thread_name"] == "My New Thread Name"
        assert data["metadata"]["custom_tag"] == "important"

        # IMPORTANT: Verify that old fields did NOT disappear
        assert data["metadata"]["graph_id"] == "test-graph-v1"
        assert data["metadata"]["existing_user_field"] == "do-not-touch"

    def test_update_thread_overwrite_field(self):
        """Test that existing metadata keys can be updated"""
        app = create_test_app(include_runs=False, include_threads=True)

        thread = _thread_row("thread-update-2", metadata={"status": "draft", "count": 1})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

            async def execute(self, stmt: Update, *args: Any, **kwargs: Any) -> Mock:
                apply_thread_metadata_merge(stmt, thread)
                return Mock(scalar_one_or_none=Mock(return_value=thread.thread_id))

            async def commit(self):
                pass

            async def refresh(self, obj):
                pass

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = make_client(app)

        # Update the existing field 'count'
        resp = client.patch("/threads/thread-update-2", json={"metadata": {"count": 2}})

        assert resp.status_code == 200
        data = resp.json()
        assert data["metadata"]["status"] == "draft"  # did not change
        assert data["metadata"]["count"] == 2  # updated

    def test_update_thread_not_found(self):
        """Test updating a non-existent thread"""
        app = create_test_app(include_runs=False, include_threads=True)

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return None

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = make_client(app)

        resp = client.patch("/threads/missing-thread", json={"metadata": {"a": 1}})
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"]

    def test_update_thread_returns_404_when_filtered_update_matches_no_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = create_test_app(include_runs=False, include_threads=True)
        thread = _thread_row("thread-update-filter", metadata={"locked": False})
        auth_filter = {"locked": False}
        monkeypatch.setattr(threads_module, "handle_event", AsyncMock(return_value=auth_filter))

        class Session(DummySessionBase):
            async def scalar(self, stmt: Select[Any]) -> DummyThread:
                assert auth_filter in stmt.compile(dialect=postgresql.dialect()).params.values()
                return thread

            async def execute(self, stmt: Update) -> Mock:
                assert auth_filter in stmt.compile(dialect=postgresql.dialect()).params.values()
                return Mock(scalar_one_or_none=Mock(return_value=None))

            async def commit(self) -> None:
                pytest.fail("A PATCH that matched no row must not commit")

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        response = make_client(app).patch("/threads/thread-update-filter", json={"metadata": {"title": "updated"}})
        assert response.status_code == 404, response.text

    def test_update_thread_empty_body(self):
        """Test patch with empty body (should just update timestamp, not crash)"""
        app = create_test_app(include_runs=False, include_threads=True)
        thread = _thread_row("thread-update-3", metadata={"initial": True})

        class Session(DummySessionBase):
            async def scalar(self, _stmt):
                return thread

            async def execute(self, stmt: Update, *args: Any, **kwargs: Any) -> Mock:
                apply_thread_metadata_merge(stmt, thread)
                return Mock(scalar_one_or_none=Mock(return_value=thread.thread_id))

            async def commit(self):
                pass

            async def refresh(self, obj):
                pass

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        client = make_client(app)

        # Empty JSON or JSON without metadata
        resp = client.patch("/threads/thread-update-3", json={})

        assert resp.status_code == 200
        data = resp.json()
        # Data should not have changed
        assert data["metadata"]["initial"] is True


class TestDeleteThreadHook:
    """DELETE /threads/{thread_id} reaches the thread-deleted hook only once its delete commits."""

    @pytest.fixture
    def mock_checkpointer(self, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
        checkpointer = AsyncMock()
        db = MagicMock()
        db.get_checkpointer.return_value = checkpointer
        monkeypatch.setattr(threads_module, "db_manager", db)
        return checkpointer

    @pytest.fixture
    def committed(self) -> list[bool]:
        return []

    @pytest.fixture
    def hook_calls(self, monkeypatch: pytest.MonkeyPatch, committed: list[bool]) -> list[tuple[list[Any], bool]]:
        calls: list[tuple[list[Any], bool]] = []

        def record(events: Iterable[Any]) -> None:
            calls.append((list(events), bool(committed)))

        monkeypatch.setattr(threads_module, "notify_threads_deleted", record)
        return calls

    def _client(self, thread: object, committed: list[bool], statements: list[object] | None = None) -> TestClient:
        app = create_test_app(include_runs=False, include_threads=True)

        class Session(DummySessionBase):
            async def scalar(self, stmt: object) -> object:
                if statements is not None:
                    statements.append(stmt)
                return thread

            async def delete(self, obj: object) -> None:
                pass

            async def commit(self) -> None:
                committed.append(True)

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        return TestClient(app, raise_server_exceptions=False)

    def test_notifies_hook_with_owner_and_metadata_after_commit(
        self, mock_checkpointer: AsyncMock, committed: list[bool], hook_calls: list[tuple[list[Any], bool]]
    ) -> None:
        thread = _thread_row("test-123", metadata={"box": "1"}, user_id="test-user")
        statements: list[object] = []

        resp = self._client(thread, committed, statements).delete("/threads/test-123")

        assert resp.status_code == 200
        assert hook_calls == [([{"thread_id": "test-123", "user_id": "test-user", "metadata": {"box": "1"}}], True)]
        deletes = [stmt for stmt in statements if isinstance(stmt, Delete)]
        assert len(deletes) == 1
        # Only a returned row tells this delete from a concurrent one that committed first.
        # The event comes from the row the DELETE returns, not from the read before it.
        assert str(deletes[0].compile(dialect=postgresql.dialect())).endswith(
            "RETURNING thread.thread_id, thread.user_id, thread.metadata_json"
        )

    def test_event_carries_the_metadata_the_delete_returned(
        self, mock_checkpointer: AsyncMock, committed: list[bool], hook_calls: list[tuple[list[Any], bool]]
    ) -> None:
        """Metadata written while the delete waited on runs and checkpoints reaches the hook."""
        read = _thread_row("test-123", metadata={"box": "1"}, user_id="test-user")
        deleted = _thread_row("test-123", metadata={"box": "2"}, user_id="test-user")
        app = create_test_app(include_runs=False, include_threads=True)

        class Session(DummySessionBase):
            async def scalar(self, stmt: object) -> object:
                return deleted if isinstance(stmt, Delete) else read

            async def commit(self) -> None:
                committed.append(True)

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        resp = TestClient(app, raise_server_exceptions=False).delete("/threads/test-123")

        assert resp.status_code == 200
        assert hook_calls == [([{"thread_id": "test-123", "user_id": "test-user", "metadata": {"box": "2"}}], True)]

    def test_delete_that_removed_no_row_notifies_nothing(
        self, mock_checkpointer: AsyncMock, committed: list[bool], hook_calls: list[tuple[list[Any], bool]]
    ) -> None:
        """A concurrent delete that committed first already reported the thread; this one matched no row."""
        thread = _thread_row("test-123")
        app = create_test_app(include_runs=False, include_threads=True)

        class Session(DummySessionBase):
            async def scalar(self, stmt: object) -> object:
                return None if isinstance(stmt, Delete) else thread

            async def commit(self) -> None:
                committed.append(True)

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        resp = TestClient(app, raise_server_exceptions=False).delete("/threads/test-123")

        assert resp.status_code == 200
        assert committed == [True]
        assert hook_calls == []

    def test_unknown_thread_notifies_nothing(
        self, mock_checkpointer: AsyncMock, committed: list[bool], hook_calls: list[tuple[list[Any], bool]]
    ) -> None:
        resp = self._client(None, committed).delete("/threads/missing")

        assert resp.status_code == 404
        assert hook_calls == []

    def test_failed_checkpoint_delete_notifies_nothing(
        self, mock_checkpointer: AsyncMock, committed: list[bool], hook_calls: list[tuple[list[Any], bool]]
    ) -> None:
        mock_checkpointer.adelete_thread.side_effect = PsycopgError("checkpoint backend down")
        thread = _thread_row("test-123")

        resp = self._client(thread, committed).delete("/threads/test-123")

        assert resp.status_code == 500
        assert hook_calls == []


class TestHandlerColumnFilter:
    """A handler filter keyed on a thread column narrows by that column, not by metadata (#360)."""

    @staticmethod
    def _list_threads_sql(monkeypatch: pytest.MonkeyPatch, handler_filter: dict[str, Any]) -> tuple[int, str]:
        app = create_test_app(include_runs=False, include_threads=True)
        statements: list[Any] = []

        class Session(DummySessionBase):
            async def scalars(self, stmt: Any = None) -> DummyScalarResult:
                statements.append(stmt)
                return DummyScalarResult([])

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "handle_event", AsyncMock(return_value=handler_filter))

        resp = make_client(app).get("/threads")

        return resp.status_code, str(statements[0].compile(dialect=postgresql.dialect()))

    def test_status_from_a_handler_filters_the_status_column(self, monkeypatch: pytest.MonkeyPatch) -> None:
        status_code, sql = self._list_threads_sql(monkeypatch, {"status": "idle"})

        assert status_code == 200
        assert "thread.status = " in sql
        assert "@>" not in sql

    def test_other_handler_keys_still_filter_metadata(self, monkeypatch: pytest.MonkeyPatch) -> None:
        status_code, sql = self._list_threads_sql(monkeypatch, {"team_id": "t1"})

        assert status_code == 200
        assert "thread.metadata_json @> " in sql
        assert "thread.status = " not in sql

    def test_column_filter_with_an_unsupported_operator_is_500(self, monkeypatch: pytest.MonkeyPatch) -> None:
        app = create_test_app(include_runs=False, include_threads=True)
        app.dependency_overrides[core_get_session] = override_get_session_dep(DummySessionBase)
        monkeypatch.setattr(threads_module, "handle_event", AsyncMock(return_value={"status": {"$contains": "idle"}}))

        resp = make_client(app).get("/threads")

        assert resp.status_code == 500
        assert "'status' column" in resp.text

    def test_envelope_and_sibling_with_the_same_key_both_filter(self, monkeypatch: pytest.MonkeyPatch) -> None:
        status_code, sql = self._list_threads_sql(
            monkeypatch,
            {"metadata": {"$or": [{"team": "t1"}, {"team": "t2"}]}, "$or": [{"status": "idle"}, {"status": "busy"}]},
        )

        assert status_code == 200
        assert sql.count(" OR ") == 2
        assert "thread.metadata_json @> " in sql
        assert "thread.status = " in sql

    @pytest.mark.parametrize(
        "handler_filter",
        [{"metadata": {}}, {"$or": [{"metadata": {}}, {"status": "idle"}]}],
        ids=["top_level", "in_or_branch"],
    )
    def test_empty_metadata_envelope_is_500(
        self, monkeypatch: pytest.MonkeyPatch, handler_filter: dict[str, Any]
    ) -> None:
        app = create_test_app(include_runs=False, include_threads=True)
        app.dependency_overrides[core_get_session] = override_get_session_dep(DummySessionBase)
        monkeypatch.setattr(threads_module, "handle_event", AsyncMock(return_value=handler_filter))

        resp = make_client(app).get("/threads")

        assert resp.status_code == 500
        assert "empty 'metadata' envelope" in resp.text


_CACHED_VALUES = {"messages": [{"type": "ai", "content": "done"}]}
_CACHED_INTERRUPTS = {"task-1": [{"value": "approve?", "id": "int-1"}]}


def _cached_thread_row(thread_id: str = "cached-thread") -> Any:
    thread = _thread_row(thread_id, metadata={"graph_id": "test-graph"})
    thread.values_json = _CACHED_VALUES
    thread.interrupts_json = _CACHED_INTERRUPTS
    return thread


class TestThreadValuesInResponses:
    """Thread responses carry the cached values and task-keyed interrupts."""

    @staticmethod
    def _client(thread: Any) -> TestClient:
        app = create_test_app(include_runs=False, include_threads=True)

        class Session(DummySessionBase):
            async def scalar(self, _stmt: Any) -> Any:
                return thread

            async def scalars(self, stmt: Any = None) -> DummyScalarResult:
                return DummyScalarResult([thread])

            async def execute(self, stmt: Any, *args: Any, **kwargs: Any) -> Mock:
                apply_thread_metadata_merge(stmt, thread)
                return Mock(scalar_one_or_none=Mock(return_value=thread.thread_id))

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        return make_client(app)

    def test_get_returns_cached_values_and_interrupts(self) -> None:
        resp = self._client(_cached_thread_row()).get("/threads/cached-thread")

        assert resp.status_code == 200
        assert resp.json()["values"] == _CACHED_VALUES
        assert resp.json()["interrupts"] == _CACHED_INTERRUPTS

    def test_search_returns_cached_values_and_interrupts(self) -> None:
        resp = self._client(_cached_thread_row()).post("/threads/search", json={})

        assert resp.status_code == 200
        [thread] = resp.json()
        assert thread["values"] == _CACHED_VALUES
        assert thread["interrupts"] == _CACHED_INTERRUPTS

    def test_patch_returns_cached_values_and_interrupts(self) -> None:
        resp = self._client(_cached_thread_row()).patch("/threads/cached-thread", json={"metadata": {"k": "v"}})

        assert resp.status_code == 200
        assert resp.json()["metadata"]["k"] == "v"
        assert resp.json()["values"] == _CACHED_VALUES
        assert resp.json()["interrupts"] == _CACHED_INTERRUPTS

    def test_create_do_nothing_returns_the_existing_threads_cached_values(self) -> None:
        app = create_test_app(include_runs=False, include_threads=True)
        client = make_client(_conflicting_app(app, _cached_thread_row()))

        resp = client.post("/threads", json={"thread_id": "cached-thread", "if_exists": "do_nothing"})

        assert resp.status_code == 200
        assert resp.json()["values"] == _CACHED_VALUES
        assert resp.json()["interrupts"] == _CACHED_INTERRUPTS

    def test_thread_without_a_cache_has_null_values_and_no_interrupts(self) -> None:
        resp = self._client(_thread_row("fresh-thread")).get("/threads/fresh-thread")

        assert resp.status_code == 200
        assert resp.json()["values"] is None
        assert resp.json()["interrupts"] == {}

    def test_new_thread_has_null_values_and_no_interrupts(self) -> None:
        app = create_test_app(include_runs=False, include_threads=True)
        override_session_dependency(app, BasicSession)

        resp = make_client(app).post("/threads", json={})

        assert resp.status_code == 200
        assert resp.json()["values"] is None
        assert resp.json()["interrupts"] == {}

    def test_unpaginated_list_leaves_the_cache_out_and_unloaded(self) -> None:
        app = create_test_app(include_runs=False, include_threads=True)
        statements: list[Any] = []

        class Session(DummySessionBase):
            async def scalars(self, stmt: Any = None) -> DummyScalarResult:
                statements.append(stmt)
                return DummyScalarResult([_thread_row("thread-1")])

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)

        resp = make_client(app).get("/threads")

        assert resp.status_code == 200
        [thread] = resp.json()["threads"]
        assert "values" not in thread
        assert "interrupts" not in thread
        sql = str(statements[0].compile(dialect=postgresql.dialect()))
        assert "values_json" not in sql
        assert "interrupts_json" not in sql


class TestUpdateStateRefreshesThreadValues:
    """POST /threads/{id}/state re-caches the thread's latest state after writing a checkpoint."""

    @staticmethod
    def _post(monkeypatch: pytest.MonkeyPatch, snapshot: Any) -> tuple[Any, AsyncMock, AsyncMock]:
        app = create_test_app(include_runs=False, include_threads=True)
        thread = _thread_row("test-123", metadata={"graph_id": "test-graph"})

        class Session(DummySessionBase):
            async def scalar(self, _stmt: Any) -> Any:
                return thread

        app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
        monkeypatch.setattr(threads_module, "_get_session_maker", lambda: Session)
        store = AsyncMock()
        monkeypatch.setattr(threads_module, "store_thread_values", store)

        graph = AsyncMock()
        graph.aget_state.return_value = snapshot
        bound = AsyncMock()
        bound.aupdate_state.return_value = {"configurable": {"checkpoint_id": "new-cp", "checkpoint_ns": ""}}
        graph.with_config = Mock(return_value=bound)

        with patch("aegra_api.services.langgraph_service.get_langgraph_service") as mock_get_service:
            mock_get_service.return_value.get_graph = create_get_graph_mock(return_value=graph)
            resp = make_client(app).post(
                "/threads/test-123/state", json={"values": {"foo": "bar"}, "checkpoint_id": "old-cp"}
            )
        return resp, graph, store

    def test_caches_the_latest_checkpoint_read_without_the_request_checkpoint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        snapshot = StateSnapshot(
            values={"foo": "bar"},
            next=(),
            config={"configurable": {"thread_id": "test-123", "checkpoint_ns": "", "checkpoint_id": "new-cp"}},
            metadata={},
            created_at=None,
            parent_config=None,
            tasks=(),
            interrupts=(),
        )

        resp, graph, store = self._post(monkeypatch, snapshot)

        assert resp.status_code == 200
        read_config = graph.aget_state.await_args.args[0]
        assert "checkpoint_id" not in read_config["configurable"]
        thread_id, thread_values = store.await_args.args
        assert thread_id == "test-123"
        assert (thread_values.values, thread_values.checkpoint_id) == ({"foo": "bar"}, "new-cp")
        assert store.await_args.kwargs == {"user_id": "test-user"}

    def test_unreadable_state_keeps_the_cache_and_the_update(self, monkeypatch: pytest.MonkeyPatch) -> None:
        resp, _graph, store = self._post(monkeypatch, None)

        assert resp.status_code == 200
        assert resp.json()["checkpoint"]["checkpoint_id"] == "new-cp"
        store.assert_not_awaited()


def _search_client(threads: list[Any], statements: list[Any]) -> TestClient:
    app = create_test_app(include_runs=False, include_threads=True)

    class Session(DummySessionBase):
        async def scalars(self, stmt: Any = None) -> DummyScalarResult:
            statements.append(stmt)
            return DummyScalarResult(threads)

    app.dependency_overrides[core_get_session] = override_get_session_dep(Session)
    return make_client(app)


def _sql(stmt: Any) -> str:
    return str(stmt.compile(dialect=postgresql.dialect()))


class TestSearchSelectAndExtract:
    """POST /threads/search with ids, values, select and extract."""

    def test_deepagents_task_check_returns_selected_fields_and_the_last_message(self) -> None:
        statements: list[Any] = []
        client = _search_client([_cached_thread_row()], statements)

        resp = client.post(
            "/threads/search",
            json={
                "ids": ["cached-thread"],
                "limit": 1,
                "select": ["thread_id", "status", "interrupts"],
                "extract": {"last_message": "values.messages[-1]"},
            },
        )

        assert resp.status_code == 200
        assert resp.json() == [
            {
                "thread_id": "cached-thread",
                "status": "idle",
                "interrupts": _CACHED_INTERRUPTS,
                "extracted": {"last_message": {"type": "ai", "content": "done"}},
            }
        ]
        sql = _sql(statements[0])
        assert "thread.thread_id IN" in sql
        assert "thread.user_id =" in sql

    def test_status_only_select_leaves_the_cached_state_unloaded(self) -> None:
        statements: list[Any] = []
        client = _search_client([_thread_row("thread-1")], statements)

        resp = client.post("/threads/search", json={"ids": ["thread-1"], "select": ["thread_id", "status"]})

        assert resp.status_code == 200
        assert resp.json() == [{"thread_id": "thread-1", "status": "idle"}]
        sql = _sql(statements[0])
        assert "values_json" not in sql
        assert "interrupts_json" not in sql

    def test_extract_from_values_loads_values_but_not_interrupts(self) -> None:
        statements: list[Any] = []
        client = _search_client([_cached_thread_row()], statements)

        resp = client.post(
            "/threads/search",
            json={"select": ["thread_id"], "extract": {"first": "values.messages[0].content"}},
        )

        assert resp.status_code == 200
        assert resp.json() == [{"thread_id": "cached-thread", "extracted": {"first": "done"}}]
        sql = _sql(statements[0])
        assert "values_json" in sql
        assert "interrupts_json" not in sql

    def test_extract_reads_metadata_and_interrupts_and_nulls_missing_paths(self) -> None:
        client = _search_client([_cached_thread_row()], [])

        resp = client.post(
            "/threads/search",
            json={
                "select": ["thread_id"],
                "extract": {
                    "graph": "metadata.graph_id",
                    "question": "interrupts.task-1[0].value",
                    "missing": "values.messages[5]",
                    "wrong_type": "values.messages.content",
                },
            },
        )

        assert resp.status_code == 200
        [thread] = resp.json()
        assert thread["extracted"] == {
            "graph": "test-graph",
            "question": "approve?",
            "missing": None,
            "wrong_type": None,
        }

    def test_extract_on_a_thread_without_cached_values_reads_null(self) -> None:
        client = _search_client([_thread_row("fresh-thread")], [])

        resp = client.post("/threads/search", json={"extract": {"last": "values.messages[-1]"}})

        assert resp.status_code == 200
        [thread] = resp.json()
        assert thread["extracted"] == {"last": None}
        assert thread["values"] is None

    def test_extract_without_select_returns_the_full_thread_plus_extracted(self) -> None:
        client = _search_client([_cached_thread_row()], [])

        resp = client.post("/threads/search", json={"extract": {"last": "values.messages[-1].content"}})

        assert resp.status_code == 200
        [thread] = resp.json()
        assert set(thread) == {
            "thread_id",
            "status",
            "metadata",
            "user_id",
            "created_at",
            "updated_at",
            "values",
            "interrupts",
            "extracted",
        }
        assert thread["values"] == _CACHED_VALUES
        assert thread["extracted"] == {"last": "done"}

    def test_select_values_returns_the_cached_values(self) -> None:
        client = _search_client([_cached_thread_row()], [])

        resp = client.post("/threads/search", json={"select": ["values", "metadata"]})

        assert resp.status_code == 200
        assert resp.json() == [{"values": _CACHED_VALUES, "metadata": {"graph_id": "test-graph"}}]

    def test_without_select_or_extract_the_response_is_the_full_thread(self) -> None:
        client = _search_client([_cached_thread_row()], [])

        resp = client.post("/threads/search", json={"ids": ["cached-thread"]})

        assert resp.status_code == 200
        [thread] = resp.json()
        assert "extracted" not in thread
        assert thread["user_id"] == "test-user"
        assert thread["values"] == _CACHED_VALUES

    def test_without_select_a_thread_without_cached_values_keeps_null_values(self) -> None:
        client = _search_client([_thread_row("fresh-thread")], [])

        resp = client.post("/threads/search", json={})

        assert resp.status_code == 200
        [thread] = resp.json()
        assert thread["values"] is None
        assert thread["interrupts"] == {}
        assert "extracted" not in thread

    def test_values_filter_uses_jsonb_containment_on_the_cached_values(self) -> None:
        statements: list[Any] = []
        client = _search_client([], statements)

        resp = client.post("/threads/search", json={"values": {"status": "done"}})

        assert resp.status_code == 200
        assert "thread.values_json @>" in _sql(statements[0])

    def test_empty_select_returns_the_full_thread(self) -> None:
        client = _search_client([_cached_thread_row()], [])

        resp = client.post("/threads/search", json={"select": []})

        assert resp.status_code == 200
        body = resp.json()[0]
        assert body["thread_id"] == "cached-thread"
        assert body["values"]["messages"][-1]["content"] == "done"
        assert body["interrupts"] == _CACHED_INTERRUPTS

    def test_keys_starting_with_sa_survive_in_values_metadata_and_extracted(self) -> None:
        thread = _thread_row("sa-thread", metadata={"_sample": "m"})
        thread.values_json = {"_sample": 1, "nested": {"_sa": 2}}
        thread.interrupts_json = {}
        client = _search_client([thread], [])

        resp = client.post(
            "/threads/search",
            json={"select": ["metadata", "values"], "extract": {"sample": "values.nested._sa", "m": "metadata.title"}},
        )

        assert resp.status_code == 200
        [body] = resp.json()
        assert body["metadata"]["_sample"] == "m"
        assert body["values"] == {"_sample": 1, "nested": {"_sa": 2}}
        assert set(body["extracted"]) == {"sample", "m"}

    def test_extract_of_a_private_key_reads_null(self) -> None:
        client = _search_client([_cached_thread_row()], [])

        resp = client.post("/threads/search", json={"select": ["thread_id"], "extract": {"a": "values.__class__"}})

        assert resp.status_code == 200
        assert resp.json() == [{"thread_id": "cached-thread", "extracted": {"a": None}}]

    def test_empty_ids_list_filters_nothing(self) -> None:
        statements: list[Any] = []
        client = _search_client([], statements)

        resp = client.post("/threads/search", json={"ids": []})

        assert resp.status_code == 200
        assert "thread.thread_id IN" not in _sql(statements[0])

    def test_select_keeps_sort_and_pagination(self) -> None:
        statements: list[Any] = []
        client = _search_client([], statements)

        resp = client.post(
            "/threads/search",
            json={"select": ["thread_id"], "sort_by": "updated_at", "sort_order": "asc", "limit": 5, "offset": 10},
        )

        assert resp.status_code == 200
        stmt = statements[0]
        assert "ORDER BY thread.updated_at ASC, thread.thread_id ASC" in _sql(stmt)
        assert stmt._limit == 5
        assert stmt._offset == 10

    def test_auth_handler_sees_the_filters_but_not_select_or_extract(self) -> None:
        client = _search_client([], [])
        handled = AsyncMock(return_value=None)

        with patch.object(threads_module, "handle_event", handled):
            resp = client.post(
                "/threads/search",
                json={"ids": ["t-1"], "values": {"a": 1}, "select": ["thread_id"], "extract": {"x": "values.a"}},
            )

        assert resp.status_code == 200
        value = handled.await_args.args[1]
        assert value["ids"] == ["t-1"]
        assert value["values"] == {"a": 1}
        assert "select" not in value
        assert "extract" not in value

    @pytest.mark.parametrize(
        ("body", "message"),
        [
            ({"select": ["thread_id", "nope"]}, "Input should be"),
            ({"extract": {f"a{i}": "values.a" for i in range(11)}}, "at most 10 paths"),
            ({"extract": {"bad-alias": "values.a"}}, "must match"),
            ({"extract": {"status": "values.a"}}, "is a thread field name"),
            ({"extract": {"a": "config.configurable.thread_id"}}, "must start with one of"),
            ({"extract": {"a": "values.messages[-1"}}, "malformed"),
            ({"extract": {"a": "values." + "k" * 256}}, "the limit is 256"),
            ({"extract": {"a": "values" + ".k" * 33}}, "more than 32 steps"),
            ({"extract": {"a" * 65: "values.a"}}, "the limit is 64"),
            ({"values": "done"}, "valid dictionary"),
        ],
    )
    def test_invalid_projection_returns_422_with_the_reason(self, body: dict[str, Any], message: str) -> None:
        client = _search_client([], [])

        resp = client.post("/threads/search", json=body)

        assert resp.status_code == 422
        assert message in resp.text

    def test_ten_long_extract_paths_over_many_rows_return_422_before_the_query(self) -> None:
        statements: list[Any] = []
        client = _search_client([_cached_thread_row(f"t-{i}") for i in range(1000)], statements)
        path = "metadata" + ".a" * 50_000
        body = {"limit": 1000, "select": ["thread_id"], "extract": {f"p{i}": path for i in range(10)}}

        started = time.perf_counter()
        resp = client.post("/threads/search", json=body)
        elapsed = time.perf_counter() - started

        assert resp.status_code == 422
        assert "the limit is 256" in resp.text
        assert statements == []
        assert elapsed < 2

    def test_extract_parses_each_path_once_per_request_not_per_row(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[str] = []
        real_parse = threads_module.parse_extract_path

        def counting_parse(path: str) -> ExtractPath:
            calls.append(path)
            return real_parse(path)

        monkeypatch.setattr(threads_module, "parse_extract_path", counting_parse)
        client = _search_client([_cached_thread_row(f"t-{i}") for i in range(50)], [])
        deep_path = "metadata" + ".a" * 32

        resp = client.post(
            "/threads/search",
            json={"select": ["thread_id"], "extract": {"last": "values.messages[-1].content", "deep": deep_path}},
        )

        assert resp.status_code == 200
        body = resp.json()
        assert len(body) == 50
        assert all(row["extracted"] == {"last": "done", "deep": None} for row in body)
        assert sorted(calls) == sorted(["values.messages[-1].content", deep_path])

    def test_search_schema_items_require_no_field_and_carry_extracted(self) -> None:
        schema = _search_client([], []).get("/openapi.json").json()

        ok = schema["paths"]["/threads/search"]["post"]["responses"]["200"]
        item_ref = ok["content"]["application/json"]["schema"]["items"]["$ref"]
        item = schema["components"]["schemas"][item_ref.rsplit("/", 1)[-1]]
        assert "required" not in item
        assert "extracted" in item["properties"]
        assert {"thread_id", "user_id"} <= set(schema["components"]["schemas"]["Thread"]["required"])
