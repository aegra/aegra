"""Unit tests for standard run endpoints (create, get, list, update, join)."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import get_args
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict
from redis import RedisError
from sqlalchemy.dialects import postgresql

from aegra_api.api.runs import (
    _request_run_interruption,
    create_run,
    get_run,
    join_run,
    list_runs,
    update_run,
)
from aegra_api.core.orm import Assistant as AssistantORM
from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.models import Run, RunCreate, RunStatus, User
from aegra_api.models.runs import RunSelectField
from aegra_api.services.graph_factory import _FACTORY_CONTEXT_TYPES
from aegra_api.services.run_preparation import Admission, _apply_create_run_auth


class TestRunsEndpoints:
    """Test standard run endpoints."""

    @pytest.fixture
    def mock_user(self) -> User:
        return User(identity="test-user", scopes=[])

    @pytest.fixture
    def mock_session(self) -> AsyncMock:
        session = AsyncMock()
        session.refresh = AsyncMock()
        session.add = MagicMock()  # session.add is synchronous
        return session

    @pytest.fixture
    def sample_thread(self) -> ThreadORM:
        return ThreadORM(
            thread_id="test-thread-123",
            user_id="test-user",
            status="idle",
            metadata_json={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

    @pytest.fixture
    def sample_assistant(self) -> AssistantORM:
        return AssistantORM(
            assistant_id="test-assistant",
            graph_id="test-graph",
            config={"configurable": {"default_key": "val"}},
            context={"default_ctx": "val"},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

    @pytest.mark.asyncio
    async def test_create_run_success(
        self, mock_user: User, mock_session: AsyncMock, sample_assistant: AssistantORM
    ) -> None:
        """Test successful run creation."""
        thread_id = "test-thread-123"
        run_id = str(uuid4())

        request = RunCreate(
            assistant_id="test-assistant",
            input={"message": "hello"},
            config={"configurable": {"key": "value"}},
        )

        # Mock dependencies
        with (
            patch("aegra_api.services.run_preparation._validate_resume_command", new_callable=AsyncMock),
            patch("aegra_api.services.run_preparation.get_langgraph_service") as mock_lg_service,
            patch(
                "aegra_api.services.run_preparation.resolve_assistant_id",
                return_value="test-assistant",
            ),
            patch("aegra_api.services.run_preparation.update_thread_metadata", new_callable=AsyncMock),
            patch("aegra_api.services.run_preparation.set_thread_status", new_callable=AsyncMock),
            patch("aegra_api.services.run_preparation.uuid4", return_value=run_id),
            patch(
                "aegra_api.services.run_preparation.executor.submit",
                new_callable=AsyncMock,
            ) as mock_submit,
            patch("aegra_api.api.runs.active_runs", {}),
        ):
            mock_lg_service.return_value.list_graphs.return_value = ["test-graph"]

            # DB setup: first scalar = thread ownership check (None = new thread), second = assistant
            mock_session.scalar.side_effect = [None, sample_assistant]
            # No in-flight run on the thread → multitask gate lets this run start now.
            no_active = MagicMock()
            no_active.all.return_value = []
            mock_session.scalars.return_value = no_active

            result = await create_run(thread_id, request, mock_user, mock_session)

            # Assertions
            assert isinstance(result, Run)
            assert result.run_id == run_id
            assert result.thread_id == thread_id
            assert result.status == "pending"
            assert result.input == {"message": "hello"}

            # Verify DB interactions
            mock_session.add.assert_called_once()
            mock_session.commit.assert_called_once()

            # Verify background execution submission
            mock_submit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_create_run_assistant_not_found(
        self, mock_user: User, mock_session: AsyncMock, sample_thread: ThreadORM
    ) -> None:
        """Test creation with non-existent assistant."""
        thread_id = "test-thread-123"
        request = RunCreate(assistant_id="nonexistent", input={})

        with (
            patch("aegra_api.services.run_preparation._validate_resume_command", new_callable=AsyncMock),
            patch("aegra_api.services.run_preparation.get_langgraph_service") as mock_lg_service,
            patch("aegra_api.services.run_preparation.resolve_assistant_id", return_value="nonexistent"),
        ):
            mock_lg_service.return_value.list_graphs.return_value = ["test-graph"]

            # First scalar call: thread ownership check (pass). Second: assistant lookup (None).
            mock_session.scalar.side_effect = [sample_thread, None]

            with pytest.raises(HTTPException) as exc:
                await create_run(thread_id, request, mock_user, mock_session)

            assert exc.value.status_code == 404
            assert "Assistant" in str(exc.value.detail) and "not found" in str(exc.value.detail)

    @pytest.mark.asyncio
    async def test_create_run_graph_not_found(
        self, mock_user: User, mock_session: AsyncMock, sample_assistant: AssistantORM
    ) -> None:
        """Test creation where assistant's graph is missing."""
        thread_id = "test-thread-123"
        request = RunCreate(assistant_id="test-assistant", input={})

        with (
            patch("aegra_api.services.run_preparation._validate_resume_command", new_callable=AsyncMock),
            patch("aegra_api.services.run_preparation.get_langgraph_service") as mock_lg_service,
            patch(
                "aegra_api.services.run_preparation.resolve_assistant_id",
                return_value="test-assistant",
            ),
        ):
            # Graph not in available graphs
            mock_lg_service.return_value.list_graphs.return_value = ["other-graph"]

            mock_session.scalar.side_effect = [None, sample_assistant]

            with pytest.raises(HTTPException) as exc:
                await create_run(thread_id, request, mock_user, mock_session)

            assert exc.value.status_code == 404
            assert "Graph" in str(exc.value.detail)

    @pytest.mark.asyncio
    async def test_create_run_config_context_allowed(
        self, mock_user: User, mock_session: AsyncMock, sample_thread: ThreadORM
    ) -> None:
        """Test both configurable and context are accepted."""
        thread_id = "test-thread-123"
        request = RunCreate(
            assistant_id="test-assistant",
            input={},
            config={"configurable": {"a": 1}},
            context={"b": 1},
        )

        with (
            patch("aegra_api.services.run_preparation._validate_resume_command", new_callable=AsyncMock),
            patch("aegra_api.services.run_preparation.get_langgraph_service") as mock_lg_service,
            patch(
                "aegra_api.services.run_preparation.resolve_assistant_id",
                return_value="test-assistant",
            ),
        ):
            mock_lg_service.return_value.list_graphs.return_value = ["test-graph"]
            # First scalar call: thread ownership check (pass). Second: assistant lookup (None).
            mock_session.scalar.side_effect = [sample_thread, None]

            with pytest.raises(HTTPException) as exc:
                await create_run(thread_id, request, mock_user, mock_session)

            # Validation conflict is removed; request proceeds to assistant lookup
            assert exc.value.status_code == 404
            assert "Assistant" in str(exc.value.detail) and "not found" in str(exc.value.detail)

    @pytest.mark.asyncio
    async def test_get_run_success(self, mock_user: User, mock_session: AsyncMock) -> None:
        """Test retrieving an existing run."""
        thread_id = "test-thread"
        run_id = "run-123"

        run_orm = RunORM(
            run_id=run_id,
            thread_id=thread_id,
            assistant_id="agent",
            user_id=mock_user.identity,
            status="pending",
            input={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        mock_session.scalar.return_value = run_orm

        result = await get_run(thread_id, run_id, mock_user, mock_session)

        assert result.run_id == run_id
        assert result.status == "pending"
        mock_session.refresh.assert_called_once_with(run_orm)

    @pytest.mark.asyncio
    async def test_get_run_not_found(self, mock_user: User, mock_session: AsyncMock) -> None:
        """Test retrieving non-existent run."""
        mock_session.scalar.return_value = None

        with pytest.raises(HTTPException) as exc:
            await get_run("thread", "missing", mock_user, mock_session)

        assert exc.value.status_code == 404
        assert "Run" in str(exc.value.detail)

    @pytest.mark.asyncio
    async def test_list_runs_success(self, mock_user: User, mock_session: AsyncMock) -> None:
        """Test listing runs."""
        thread_id = "test-thread"

        runs = [
            RunORM(
                run_id=f"run-{i}",
                thread_id=thread_id,
                assistant_id="agent",
                user_id=mock_user.identity,
                status="success",
                input={},
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            )
            for i in range(3)
        ]

        mock_result = MagicMock()
        mock_result.all.return_value = runs
        mock_session.scalars.return_value = mock_result

        result = await list_runs(
            thread_id,
            limit=10,
            offset=0,
            status=None,
            user=mock_user,
            session=mock_session,
        )

        assert len(result) == 3
        assert result[0].run_id == "run-0"

    @pytest.mark.asyncio
    async def test_list_runs_with_select_does_not_load_output(self, mock_user: User, mock_session: AsyncMock) -> None:
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_session.scalars.return_value = mock_result

        await list_runs(
            "t", limit=10, offset=0, status=None, fields=["run_id", "status"], user=mock_user, session=mock_session
        )

        stmt = mock_session.scalars.await_args.args[0]
        selected = str(stmt.compile(dialect=postgresql.dialect())).split("FROM")[0]
        assert selected.split() == ["SELECT", "runs.run_id,", "runs.status"]

    @pytest.mark.asyncio
    async def test_list_runs_with_select_returns_only_selected_fields(
        self, mock_user: User, mock_session: AsyncMock
    ) -> None:
        row = RunORM(
            run_id="run-0",
            thread_id="t",
            assistant_id="agent",
            user_id=mock_user.identity,
            status="success",
            created_at=datetime(2026, 11, 1, tzinfo=UTC),
            updated_at=datetime(2026, 11, 1, tzinfo=UTC),
        )
        mock_result = MagicMock()
        mock_result.all.return_value = [row]
        mock_session.scalars.return_value = mock_result

        response = await list_runs(
            "t",
            limit=10,
            offset=0,
            status=None,
            fields=["status", "run_id", "status", "created_at"],
            user=mock_user,
            session=mock_session,
        )

        assert json.loads(response.body) == [
            {"status": "success", "run_id": "run-0", "created_at": "2026-11-01T00:00:00+00:00"}
        ]

    @pytest.mark.asyncio
    async def test_list_runs_with_select_reports_a_parked_run_as_pending(
        self, mock_user: User, mock_session: AsyncMock
    ) -> None:
        row = RunORM(run_id="run-0", thread_id="t", assistant_id="agent", user_id=mock_user.identity, status="queued")
        mock_result = MagicMock()
        mock_result.all.return_value = [row]
        mock_session.scalars.return_value = mock_result

        response = await list_runs(
            "t", limit=10, offset=0, status=None, fields=["run_id", "status"], user=mock_user, session=mock_session
        )

        # The internal park state never reaches the wire, with or without ``select``.
        assert json.loads(response.body) == [{"run_id": "run-0", "status": "pending"}]

    @pytest.mark.asyncio
    async def test_list_runs_with_select_reads_multitask_strategy_from_its_column(
        self, mock_user: User, mock_session: AsyncMock
    ) -> None:
        row = RunORM(
            run_id="run-0",
            thread_id="t",
            assistant_id="agent",
            user_id=mock_user.identity,
            status="success",
            execution_params={"behavior": {"multitask_strategy": "rollback"}},
        )
        mock_result = MagicMock()
        mock_result.all.return_value = [row]
        mock_session.scalars.return_value = mock_result

        response = await list_runs(
            "t", limit=10, offset=0, status=None, fields=["multitask_strategy"], user=mock_user, session=mock_session
        )

        stmt = mock_session.scalars.await_args.args[0]
        selected = str(stmt.compile(dialect=postgresql.dialect())).split("FROM")[0]
        # Derived from execution_params, so that column is the one loaded (plus the primary key).
        assert "runs.execution_params" in selected
        assert "runs.output" not in selected
        assert json.loads(response.body) == [{"multitask_strategy": "rollback"}]

    def test_run_select_fields_cover_every_run_field(self) -> None:
        assert set(get_args(RunSelectField)) == set(Run.model_fields)

    @pytest.mark.asyncio
    async def test_update_run_cancel(self, mock_user: User, mock_session: AsyncMock) -> None:
        """Test cancelling a run."""
        thread_id = "test-thread"
        run_id = "run-123"

        run_orm = RunORM(
            run_id=run_id,
            thread_id=thread_id,
            assistant_id="agent",
            user_id=mock_user.identity,
            status="running",
            input={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        mock_session.scalar.return_value = run_orm

        with (
            patch(
                "aegra_api.api.runs.interrupt_unowned_run",
                new_callable=AsyncMock,
                return_value=False,
            ) as mock_reconcile,
            patch(
                "aegra_api.api.runs.streaming_service.interrupt_run",
                new_callable=AsyncMock,
            ) as mock_interrupt,
        ):
            result = await update_run(
                thread_id,
                run_id,
                RunStatus(run_id=run_id, status="interrupted"),
                mock_user,
                mock_session,
            )

            mock_reconcile.assert_awaited_once_with(
                mock_session, run_id, thread_id, user_id=mock_user.identity, webhook_job=None
            )
            mock_interrupt.assert_called_once_with(run_id)
            # A live worker owns it: the only write is the stop stamp, so a lost pub/sub message or a
            # task ignoring it still ends the run (heartbeat, reaper, timeout sweep).
            stamp = mock_session.execute.await_args.args[0]
            mock_session.execute.assert_awaited_once()
            assert "_interrupt_requested_at" in str(stamp.compile(compile_kwargs={"literal_binds": True}))
            mock_session.commit.assert_awaited_once()
            assert result.run_id == run_id

    @pytest.mark.asyncio
    async def test_update_run_does_not_overwrite_terminal_status(
        self,
        mock_user: User,
        mock_session: AsyncMock,
    ) -> None:
        """A late interrupt request must leave a completed run unchanged."""
        run_orm = RunORM(
            run_id="run-123",
            thread_id="test-thread",
            assistant_id="agent",
            user_id=mock_user.identity,
            status="success",
            input={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
        mock_session.scalar.return_value = run_orm

        with (
            patch("aegra_api.api.runs.interrupt_unowned_run", new_callable=AsyncMock) as mock_reconcile,
            patch("aegra_api.api.runs.streaming_service.interrupt_run", new_callable=AsyncMock) as mock_interrupt,
        ):
            result = await update_run(
                "test-thread",
                "run-123",
                RunStatus(run_id="run-123", status="interrupted"),
                mock_user,
                mock_session,
            )

        assert result.status == "success"
        mock_reconcile.assert_not_awaited()
        mock_interrupt.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_interruption_reconciles_unowned_run_before_it_starts(
        self,
        mock_session: AsyncMock,
    ) -> None:
        run_orm = RunORM(
            run_id="run-123",
            thread_id="test-thread",
            assistant_id="agent",
            user_id="test-user",
            status="pending",
            input={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
        with (
            patch(
                "aegra_api.api.runs.interrupt_unowned_run",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_reconcile,
            patch(
                "aegra_api.api.runs.streaming_service.cancel_run",
                new_callable=AsyncMock,
            ) as mock_cancel,
            patch(
                "aegra_api.api.runs.streaming_service.signal_run_cancelled",
                new_callable=AsyncMock,
            ) as mock_signal,
        ):
            await _request_run_interruption(mock_session, run_orm, "cancel")

        mock_reconcile.assert_awaited_once_with(
            mock_session,
            run_orm.run_id,
            run_orm.thread_id,
            user_id=run_orm.user_id,
            webhook_job=None,
        )
        mock_cancel.assert_awaited_once_with(run_orm.run_id, emit_end_event=False)
        mock_signal.assert_awaited_once_with(run_orm.run_id)

    @pytest.mark.asyncio
    async def test_reconciled_interrupt_uses_cooperative_stop(
        self,
        mock_session: AsyncMock,
    ) -> None:
        run_orm = RunORM(
            run_id="run-123",
            thread_id="test-thread",
            assistant_id="agent",
            user_id="test-user",
            status="pending",
            input={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        with (
            patch("aegra_api.api.runs.interrupt_unowned_run", new_callable=AsyncMock, return_value=True),
            patch("aegra_api.api.runs.streaming_service.cancel_run", new_callable=AsyncMock) as mock_cancel,
            patch(
                "aegra_api.api.runs.streaming_service.interrupt_run",
                new_callable=AsyncMock,
            ) as mock_interrupt,
            patch(
                "aegra_api.api.runs.streaming_service.signal_run_cancelled",
                new_callable=AsyncMock,
            ) as mock_signal,
        ):
            await _request_run_interruption(mock_session, run_orm, "interrupt")

        mock_interrupt.assert_awaited_once_with(run_orm.run_id, emit_end_event=False)
        mock_cancel.assert_not_awaited()
        mock_signal.assert_awaited_once_with(run_orm.run_id)

    @pytest.mark.asyncio
    async def test_reconciled_interruption_survives_terminal_signal_outage(
        self,
        mock_session: AsyncMock,
    ) -> None:
        run_orm = RunORM(
            run_id="run-123",
            thread_id="test-thread",
            assistant_id="agent",
            user_id="test-user",
            status="pending",
            input={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        with (
            patch("aegra_api.api.runs.interrupt_unowned_run", new_callable=AsyncMock, return_value=True),
            patch(
                "aegra_api.api.runs.streaming_service.cancel_run",
                new_callable=AsyncMock,
            ) as mock_cancel,
            patch(
                "aegra_api.api.runs.streaming_service.signal_run_cancelled",
                new_callable=AsyncMock,
                side_effect=RedisError("unavailable"),
            ) as mock_signal,
        ):
            await _request_run_interruption(mock_session, run_orm, "cancel")

        mock_cancel.assert_awaited_once_with(run_orm.run_id, emit_end_event=False)
        mock_signal.assert_awaited_once_with(run_orm.run_id)

    @pytest.mark.asyncio
    async def test_update_run_not_found(self, mock_user: User, mock_session: AsyncMock) -> None:
        """Test updating non-existent run."""
        mock_session.scalar.return_value = None

        with pytest.raises(HTTPException) as exc:
            await update_run(
                "t",
                "r",
                RunStatus(run_id="r", status="interrupted"),
                mock_user,
                mock_session,
            )

        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_join_run_terminal_state(self, mock_user: User, mock_session: AsyncMock) -> None:
        """Test joining a completed run returns output immediately via StreamingResponse."""
        import json

        run_orm = RunORM(
            run_id="run-1",
            thread_id="thread-1",
            user_id=mock_user.identity,
            status="success",
            input={},
            output={"result": "done"},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
        mock_session.scalar.return_value = run_orm

        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=mock_session)
        ctx.__aexit__ = AsyncMock(return_value=False)
        mock_maker = MagicMock(return_value=ctx)

        with patch("aegra_api.api.runs._get_session_maker", return_value=mock_maker):
            response = await join_run("thread-1", "run-1", mock_user)

        # join_run now returns StreamingResponse; consume body to get JSON
        assert response.media_type == "application/json"
        body = b""
        async for chunk in response.body_iterator:
            body += chunk if isinstance(chunk, bytes) else chunk.encode()
        assert json.loads(body) == {"result": "done"}

    @pytest.mark.asyncio
    async def test_join_run_active_state(self, mock_user: User, mock_session: AsyncMock) -> None:
        """Test joining an active run returns a StreamingResponse with heartbeat."""
        from fastapi.responses import StreamingResponse

        # Setup run initially in running state
        run_orm_running = RunORM(
            run_id="run-1",
            thread_id="thread-1",
            user_id=mock_user.identity,
            status="running",
            input={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        mock_session.scalar.return_value = run_orm_running

        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=mock_session)
        ctx.__aexit__ = AsyncMock(return_value=False)
        mock_maker = MagicMock(return_value=ctx)

        # Mock executor and settings for the heartbeat body
        with (
            patch("aegra_api.api.runs._get_session_maker", return_value=mock_maker),
            patch("aegra_api.services.run_waiters._get_session_maker", return_value=mock_maker),
            patch("aegra_api.services.run_waiters.executor") as mock_executor,
            patch("aegra_api.services.run_waiters.settings") as mock_settings,
        ):
            mock_executor.wait_for_completion = AsyncMock()
            mock_settings.app.KEEPALIVE_INTERVAL_SECS = 5
            mock_settings.worker.BG_JOB_TIMEOUT_SECS = 3600

            response = await join_run("thread-1", "run-1", mock_user)

        assert isinstance(response, StreamingResponse)
        assert response.media_type == "application/json"
        assert "Location" in response.headers


# Note: _resolve_context was removed from runs.py during the worker architecture
# refactor — context resolution is now handled in services/run_preparation.py.
# The equivalent tests live in tests/unit/test_services/.


class TestApplyCreateRunAuth:
    """Unit tests for the threads.create_run auth helper's config/context merge contract."""

    @pytest.fixture
    def mock_user(self) -> User:
        return User(identity="test-user", scopes=[])

    @pytest.mark.asyncio
    async def test_empty_filter_dict_wins_over_value_mutations(self, mock_user: User) -> None:
        """An explicit empty dict {} suppresses in-place value mutations.

        Regression: ``filters if filters`` treated {} as falsy and fell back to
        ``value``, applying in-place mutations despite the handler returning a dict.
        """
        request = RunCreate(assistant_id="a", input={}, config={"original": "kept"})

        def _handler(_ctx: object, value: dict) -> dict:
            value["config"] = {"injected_via_value": True}
            return {}

        with patch("aegra_api.services.run_preparation.handle_event", new_callable=AsyncMock, side_effect=_handler):
            await _apply_create_run_auth(mock_user, "t", request, session=AsyncMock(), thread_exists=False)

        assert request.config == {"original": "kept"}

    @pytest.mark.asyncio
    async def test_none_result_falls_back_to_value_mutations(self, mock_user: User) -> None:
        """A handler returning None applies its in-place value mutations."""
        request = RunCreate(assistant_id="a", input={}, config={"original": "kept"})

        def _handler(_ctx: object, value: dict) -> None:
            value["config"] = {"injected_via_value": True}
            return None

        with patch("aegra_api.services.run_preparation.handle_event", new_callable=AsyncMock, side_effect=_handler):
            await _apply_create_run_auth(mock_user, "t", request, session=AsyncMock(), thread_exists=False)

        assert request.config == {"original": "kept", "injected_via_value": True}

    @pytest.mark.asyncio
    async def test_filter_dict_overrides_merge_into_request(self, mock_user: User) -> None:
        """Config/context keys in the returned filter dict merge over the request."""
        request = RunCreate(assistant_id="a", input={}, config={"original": "kept"})

        with patch(
            "aegra_api.services.run_preparation.handle_event",
            new_callable=AsyncMock,
            # Only create_run returns overrides; assistants.read would read this dict as a filter.
            side_effect=lambda ctx, _value: (
                {"config": {"injected": True}, "context": {"injected_ctx": 2}} if ctx.action == "create_run" else None
            ),
        ):
            await _apply_create_run_auth(mock_user, "t", request, session=AsyncMock(), thread_exists=False)

        assert request.config == {"original": "kept", "injected": True}
        assert request.context == {"injected_ctx": 2}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("row", "hidden"), [(None, True), ("t", False)])
    async def test_run_on_an_existing_thread_applies_the_threads_read_filter(
        self, mock_user: User, row: str | None, hidden: bool
    ) -> None:
        request = RunCreate(assistant_id="a", input={})
        session = AsyncMock(scalar=AsyncMock(return_value=row))

        async def _handler(ctx: object, _value: dict) -> dict | None:
            return {"team": "blue"} if (ctx.resource, ctx.action) == ("threads", "read") else None

        with (
            patch("aegra_api.services.run_preparation.handle_event", new_callable=AsyncMock, side_effect=_handler),
            patch("aegra_api.core.auth_scope.get_session_maker") as own_session,
        ):
            if hidden:
                with pytest.raises(HTTPException) as exc_info:
                    await _apply_create_run_auth(mock_user, "t", request, session=session, thread_exists=True)
                assert exc_info.value.status_code == 404
            else:
                await _apply_create_run_auth(mock_user, "t", request, session=session, thread_exists=True)

        session.scalar.assert_awaited_once()
        own_session.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_on_a_new_thread_does_not_dispatch_threads_read(self, mock_user: User) -> None:
        request = RunCreate(assistant_id="a", input={})

        with patch(
            "aegra_api.services.run_preparation.handle_event", new_callable=AsyncMock, return_value=None
        ) as mock_handle:
            await _apply_create_run_auth(mock_user, "t", request, session=AsyncMock(), thread_exists=False)

        actions = [(c.args[0].resource, c.args[0].action) for c in mock_handle.await_args_list]
        assert actions == [("threads", "create_run"), ("assistants", "read")]


class _RunContext(BaseModel):
    """Context type a graph factory declares via ``ServerRuntime[_RunContext]``."""

    prompt_version: int


class _StrictRunContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_version: int


class TestCreateRunContextValidation:
    """A context the graph's declared type rejects must 422, not create a run."""

    @pytest.fixture
    def mock_user(self) -> User:
        return User(identity="test-user", scopes=[])

    @pytest.fixture
    def mock_session(self) -> AsyncMock:
        session = AsyncMock()
        session.refresh = AsyncMock()
        session.add = MagicMock()  # session.add is synchronous
        return session

    @pytest.fixture
    def declared_context_type(self) -> Iterator[None]:
        _FACTORY_CONTEXT_TYPES.clear()
        _FACTORY_CONTEXT_TYPES["test-graph"] = _RunContext
        try:
            yield
        finally:
            _FACTORY_CONTEXT_TYPES.clear()

    @pytest.fixture
    def assistant(self) -> AssistantORM:
        return AssistantORM(
            assistant_id="test-assistant",
            graph_id="test-graph",
            config={},
            context={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

    @contextmanager
    def _prepared(self, mock_session: AsyncMock, assistant: AssistantORM) -> Iterator[SimpleNamespace]:
        with (
            patch("aegra_api.services.run_preparation._validate_resume_command", new_callable=AsyncMock),
            patch("aegra_api.services.run_preparation.get_langgraph_service") as mock_lg_service,
            patch("aegra_api.services.run_preparation.resolve_assistant_id", return_value="test-assistant"),
            patch("aegra_api.services.run_preparation.update_thread_metadata", new_callable=AsyncMock) as mock_metadata,
            patch("aegra_api.services.run_preparation.set_thread_status", new_callable=AsyncMock) as mock_status,
            patch("aegra_api.services.run_preparation.executor.submit", new_callable=AsyncMock) as mock_submit,
            patch("aegra_api.api.runs.active_runs", {}),
            # An idle thread: these tests are about the context, not about admission.
            patch(
                "aegra_api.services.run_preparation._apply_multitask_strategy",
                new_callable=AsyncMock,
                return_value=Admission(should_run=True, cancel_ids=[], rollback_target=None, ended=[]),
            ),
        ):
            mock_lg_service.return_value.list_graphs.return_value = ["test-graph"]
            mock_session.scalar.side_effect = [None, assistant]
            yield SimpleNamespace(submit=mock_submit, thread_metadata=mock_metadata, thread_status=mock_status)

    @pytest.mark.asyncio
    async def test_invalid_context_returns_422_and_touches_nothing(
        self,
        mock_user: User,
        mock_session: AsyncMock,
        assistant: AssistantORM,
        declared_context_type: None,
    ) -> None:
        """Rejection precedes every write: no run row, no ghost thread, no busy status."""
        request = RunCreate(assistant_id="test-assistant", input={}, context={"prompt_version": "abc"})

        with self._prepared(mock_session, assistant) as mocks:
            with pytest.raises(HTTPException) as exc:
                await create_run("test-thread-123", request, mock_user, mock_session)

            assert exc.value.status_code == 422
            assert "context.prompt_version" in exc.value.detail
            mock_session.add.assert_not_called()
            mock_session.commit.assert_not_called()
            mocks.thread_metadata.assert_not_awaited()
            mocks.thread_status.assert_not_awaited()
            mocks.submit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_valid_context_still_creates_the_run(
        self,
        mock_user: User,
        mock_session: AsyncMock,
        assistant: AssistantORM,
        declared_context_type: None,
    ) -> None:
        request = RunCreate(assistant_id="test-assistant", input={}, context={"prompt_version": 3})

        with self._prepared(mock_session, assistant) as mocks:
            result = await create_run("test-thread-123", request, mock_user, mock_session)

        assert result.context == {"prompt_version": 3}
        mocks.submit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_graph_without_declared_type_accepts_any_context(
        self, mock_user: User, mock_session: AsyncMock, assistant: AssistantORM
    ) -> None:
        """No ``ServerRuntime[T]`` annotation → the context reaches the graph unchecked, as before."""
        _FACTORY_CONTEXT_TYPES.clear()
        request = RunCreate(assistant_id="test-assistant", input={}, context={"prompt_version": "abc"})

        with self._prepared(mock_session, assistant) as mocks:
            result = await create_run("test-thread-123", request, mock_user, mock_session)

        assert result.context == {"prompt_version": "abc"}
        mocks.submit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_context_inherited_from_the_assistant_is_validated(
        self, mock_user: User, mock_session: AsyncMock, declared_context_type: None
    ) -> None:
        """The merged context is what runs, so a bad stored context is rejected too."""
        assistant = AssistantORM(
            assistant_id="test-assistant",
            graph_id="test-graph",
            config={},
            context={"prompt_version": "abc"},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
        request = RunCreate(assistant_id="test-assistant", input={})

        with self._prepared(mock_session, assistant), pytest.raises(HTTPException) as exc:
            await create_run("test-thread-123", request, mock_user, mock_session)

        assert exc.value.status_code == 422

    @pytest.mark.asyncio
    async def test_configurable_fallback_is_validated(
        self,
        mock_user: User,
        mock_session: AsyncMock,
        assistant: AssistantORM,
        declared_context_type: None,
    ) -> None:
        """``config.configurable`` becomes the context when none is given, so it is checked."""
        request = RunCreate(
            assistant_id="test-assistant",
            input={},
            config={"configurable": {"prompt_version": "abc"}},
        )

        with self._prepared(mock_session, assistant), pytest.raises(HTTPException) as exc:
            await create_run("test-thread-123", request, mock_user, mock_session)

        assert exc.value.status_code == 422

    @pytest.mark.asyncio
    async def test_configurable_fallback_drops_keys_the_type_does_not_declare(
        self,
        mock_user: User,
        mock_session: AsyncMock,
        assistant: AssistantORM,
        declared_context_type: None,
    ) -> None:
        """Configurable also carries server-set keys, which must not trip ``extra="forbid"``."""
        _FACTORY_CONTEXT_TYPES["test-graph"] = _StrictRunContext
        request = RunCreate(
            assistant_id="test-assistant",
            input={},
            config={"configurable": {"prompt_version": 3, "thread_id": "t-1", "assistant_id": "a-1"}},
        )

        with self._prepared(mock_session, assistant) as mocks:
            result = await create_run("test-thread-123", request, mock_user, mock_session)

        assert result.context == {"prompt_version": 3}
        mocks.submit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_explicit_context_keeps_undeclared_keys_for_the_type_to_judge(
        self,
        mock_user: User,
        mock_session: AsyncMock,
        assistant: AssistantORM,
        declared_context_type: None,
    ) -> None:
        """Only the configurable fallback is filtered: a key the caller put in ``context`` is theirs."""
        _FACTORY_CONTEXT_TYPES["test-graph"] = _StrictRunContext
        request = RunCreate(assistant_id="test-assistant", input={}, context={"prompt_version": 3, "typo": 1})

        with self._prepared(mock_session, assistant), pytest.raises(HTTPException) as exc:
            await create_run("test-thread-123", request, mock_user, mock_session)

        assert exc.value.status_code == 422
