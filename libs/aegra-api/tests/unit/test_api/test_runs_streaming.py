"""Unit tests for streaming run endpoints."""

from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException
from redis import RedisError
from sqlalchemy.exc import SQLAlchemyError

from aegra_api.api.runs import create_and_stream_run, stream_run
from aegra_api.core.orm import Assistant as AssistantORM
from aegra_api.core.orm import Run as RunORM
from aegra_api.models import RunCreate, User


def _make_session_maker(session: AsyncMock) -> MagicMock:
    """Build a mock async_sessionmaker that always yields the given session."""
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=False)
    return MagicMock(return_value=ctx)


async def _single_event_stream() -> AsyncGenerator:
    """Minimal async generator standing in for the streaming service output."""
    yield "data"


class TestRunsStreamingEndpoints:
    """Test streaming run endpoints."""

    @pytest.fixture
    def mock_user(self) -> User:
        return User(identity="test-user", scopes=[])

    @pytest.fixture
    def mock_session(self) -> AsyncMock:
        session = AsyncMock()
        session.add = MagicMock()  # session.add is synchronous
        return session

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
    async def test_create_and_stream_run_success(
        self,
        mock_user: User,
        mock_session: AsyncMock,
        sample_assistant: AssistantORM,
    ) -> None:
        """Test creating and streaming a run."""
        thread_id = "test-thread-123"
        run_id = str(uuid4())

        request = RunCreate(
            assistant_id="test-assistant",
            input={"message": "stream me"},
            stream_mode=["events"],
        )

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
            patch("aegra_api.api.runs.streaming_service.stream_run_execution") as mock_stream_exec,
            patch("aegra_api.api.runs._get_session_maker", return_value=_make_session_maker(mock_session)),
        ):
            mock_lg_service.return_value.list_graphs.return_value = ["test-graph"]

            # DB setup: first scalar = thread ownership check (None = new thread), second = assistant
            mock_session.scalar.side_effect = [None, sample_assistant]
            # No in-flight run on the thread → multitask gate lets this run start now.
            no_active = MagicMock()
            no_active.all.return_value = []
            mock_session.scalars.return_value = no_active

            # Mock generator for streaming response
            async def mock_generator() -> AsyncGenerator:
                yield "data"

            mock_stream_exec.return_value = mock_generator()

            response = await create_and_stream_run(thread_id, request, mock_user)

            # Verify Response
            assert response.status_code == 200
            assert response.headers["Content-Type"] == "text/event-stream"
            assert f"/runs/{run_id}" in response.headers["Location"]

            # Verify streaming service called
            mock_stream_exec.assert_called_once()

            # Verify DB interactions
            mock_session.add.assert_called_once()
            mock_session.commit.assert_called_once()

            # Verify background execution submission
            mock_submit.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "on_disconnect,expect_handler,expect_request_cancel",
        [
            (None, True, True),  # default → cancel
            ("cancel", True, True),
            ("continue", False, False),
        ],
    )
    async def test_create_and_stream_run_disconnect_handler_wiring(
        self,
        mock_user: User,
        mock_session: AsyncMock,
        sample_assistant: AssistantORM,
        on_disconnect: str | None,
        expect_handler: bool,
        expect_request_cancel: bool,
    ) -> None:
        """``client_close_handler_callable`` is wired only when on_disconnect cancels.

        Invokes the handler manually with a fake ``http.disconnect`` message
        and verifies it routes to ``broker_manager.request_cancel``. Regression
        for the transport-layer cancel wiring introduced alongside the
        EventSourceResponse migration.
        """
        thread_id = "t"
        run_id = str(uuid4())
        if on_disconnect is None:
            request = RunCreate(assistant_id="test-assistant", input={})
        else:
            request = RunCreate(
                assistant_id="test-assistant",
                input={},
                on_disconnect=on_disconnect,
            )

        async def _fake_stream() -> AsyncGenerator:
            yield "data"

        with (
            patch("aegra_api.services.run_preparation._validate_resume_command", new_callable=AsyncMock),
            patch("aegra_api.services.run_preparation.get_langgraph_service") as mock_lg_service,
            patch("aegra_api.services.run_preparation.resolve_assistant_id", return_value="test-assistant"),
            patch("aegra_api.services.run_preparation.update_thread_metadata", new_callable=AsyncMock),
            patch("aegra_api.services.run_preparation.set_thread_status", new_callable=AsyncMock),
            patch("aegra_api.services.run_preparation.uuid4", return_value=run_id),
            patch(
                "aegra_api.services.run_preparation.executor.submit",
                new_callable=AsyncMock,
            ),
            patch("aegra_api.api.runs.active_runs", {}),
            patch("aegra_api.api.runs.streaming_service.stream_run_execution", return_value=_fake_stream()),
            patch("aegra_api.api.runs.broker_manager.request_cancel", new_callable=AsyncMock) as mock_cancel,
            patch(
                "aegra_api.api.runs.cancel_queued_run_by_id", new_callable=AsyncMock, return_value=False
            ) as mock_drop,
            patch("aegra_api.api.runs._get_session_maker", return_value=_make_session_maker(mock_session)),
        ):
            mock_lg_service.return_value.list_graphs.return_value = ["test-graph"]
            # First scalar = thread ownership check (None = new thread); second = assistant
            mock_session.scalar.side_effect = [None, sample_assistant]
            mock_session.scalars.return_value = MagicMock(all=MagicMock(return_value=[]))  # no in-flight run

            response = await create_and_stream_run(thread_id, request, mock_user)

            handler = response.client_close_handler_callable
            if not expect_handler:
                assert handler is None
                return

            assert handler is not None
            await handler({"type": "http.disconnect"})
            if expect_request_cancel:
                mock_cancel.assert_awaited_once_with(run_id, "cancel")
                # The database drop is attempted first (the run may still be parked);
                # only a run that is no longer queued reaches the broker cancel.
                mock_drop.assert_awaited_once_with(run_id, thread_id, user_id=mock_user.identity)
            else:
                mock_cancel.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_and_stream_run_handler_swallows_broker_errors(
        self,
        mock_user: User,
        mock_session: AsyncMock,
        sample_assistant: AssistantORM,
    ) -> None:
        """Broker failures in disconnect handler are logged, not re-raised.

        If the broker is unreachable when a client disconnects, the handler
        must not propagate the exception into sse-starlette's task group —
        otherwise the response teardown path breaks and the run leaks.
        """
        thread_id = "t"
        run_id = str(uuid4())
        request = RunCreate(assistant_id="test-assistant", input={})

        async def _fake_stream() -> AsyncGenerator:
            yield "data"

        with (
            patch("aegra_api.services.run_preparation._validate_resume_command", new_callable=AsyncMock),
            patch("aegra_api.services.run_preparation.get_langgraph_service") as mock_lg_service,
            patch("aegra_api.services.run_preparation.resolve_assistant_id", return_value="test-assistant"),
            patch("aegra_api.services.run_preparation.update_thread_metadata", new_callable=AsyncMock),
            patch("aegra_api.services.run_preparation.set_thread_status", new_callable=AsyncMock),
            patch("aegra_api.services.run_preparation.uuid4", return_value=run_id),
            patch(
                "aegra_api.services.run_preparation.executor.submit",
                new_callable=AsyncMock,
            ),
            patch("aegra_api.api.runs.active_runs", {}),
            patch("aegra_api.api.runs.streaming_service.stream_run_execution", return_value=_fake_stream()),
            patch(
                "aegra_api.api.runs.broker_manager.request_cancel",
                new_callable=AsyncMock,
                side_effect=RedisError("broker down"),
            ),
            patch("aegra_api.api.runs.cancel_queued_run_by_id", new_callable=AsyncMock, return_value=False),
            patch("aegra_api.api.runs._get_session_maker", return_value=_make_session_maker(mock_session)),
        ):
            mock_lg_service.return_value.list_graphs.return_value = ["test-graph"]
            # First scalar = thread ownership check (None = new thread); second = assistant
            mock_session.scalar.side_effect = [None, sample_assistant]
            mock_session.scalars.return_value = MagicMock(all=MagicMock(return_value=[]))  # no in-flight run

            response = await create_and_stream_run(thread_id, request, mock_user)
            handler = response.client_close_handler_callable
            assert handler is not None
            # Must not raise even though the broker side-effect blows up
            await handler({"type": "http.disconnect"})

    @pytest.mark.asyncio
    async def test_disconnect_drops_a_still_queued_run_without_broker_cancel(
        self,
        mock_user: User,
        mock_session: AsyncMock,
    ) -> None:
        """A double-texted run may still be parked when the client disconnects: it has no
        task for the broker to cancel, so the handler drops it in the database instead."""
        thread_id = "t"
        run_id = str(uuid4())
        request = RunCreate(assistant_id="test-assistant", input={})  # default enqueue

        with (
            patch("aegra_api.api.runs.handle_event", new_callable=AsyncMock, return_value=None),
            patch("aegra_api.api.runs._prepare_run", new_callable=AsyncMock) as mock_prepare,
            patch("aegra_api.api.runs.streaming_service.stream_run_execution", return_value=_single_event_stream()),
            patch("aegra_api.api.runs.broker_manager.request_cancel", new_callable=AsyncMock) as mock_cancel,
            patch("aegra_api.api.runs.cancel_queued_run_by_id", new_callable=AsyncMock, return_value=True) as mock_drop,
            patch("aegra_api.api.runs.streaming_service.signal_run_cancelled", new_callable=AsyncMock) as mock_signal,
            patch("aegra_api.api.runs._get_session_maker", return_value=_make_session_maker(mock_session)),
        ):
            mock_session.scalar.return_value = None
            mock_prepare.return_value = (run_id, MagicMock(), MagicMock())

            response = await create_and_stream_run(thread_id, request, mock_user)
            handler = response.client_close_handler_callable
            assert handler is not None

            await handler({"type": "http.disconnect"})

        mock_drop.assert_awaited_once_with(run_id, thread_id, user_id=mock_user.identity)
        mock_cancel.assert_not_awaited()  # nothing executes a queued run
        mock_signal.assert_awaited_once_with(run_id)  # ... so this is what ends any other client's stream

    @pytest.mark.asyncio
    async def test_disconnect_cancels_a_promoted_run_through_the_broker(
        self,
        mock_user: User,
        mock_session: AsyncMock,
    ) -> None:
        """Not queued any more (promoted, or never parked): the broker cancel goes out, so a
        run promoted between the disconnect and the drop attempt cannot keep executing."""
        thread_id = "t"
        run_id = str(uuid4())
        request = RunCreate(assistant_id="test-assistant", input={})

        with (
            patch("aegra_api.api.runs.handle_event", new_callable=AsyncMock, return_value=None),
            patch("aegra_api.api.runs._prepare_run", new_callable=AsyncMock) as mock_prepare,
            patch("aegra_api.api.runs.streaming_service.stream_run_execution", return_value=_single_event_stream()),
            patch("aegra_api.api.runs.broker_manager.request_cancel", new_callable=AsyncMock) as mock_cancel,
            patch(
                "aegra_api.api.runs.cancel_queued_run_by_id", new_callable=AsyncMock, return_value=False
            ) as mock_drop,
            patch("aegra_api.api.runs._get_session_maker", return_value=_make_session_maker(mock_session)),
        ):
            mock_session.scalar.return_value = None
            mock_prepare.return_value = (run_id, MagicMock(), MagicMock())

            response = await create_and_stream_run(thread_id, request, mock_user)
            handler = response.client_close_handler_callable
            assert handler is not None

            await handler({"type": "http.disconnect"})

        mock_drop.assert_awaited_once()
        mock_cancel.assert_awaited_once_with(run_id, "cancel")

    @pytest.mark.asyncio
    async def test_disconnect_database_failure_does_not_skip_broker_cancel(
        self,
        mock_user: User,
        mock_session: AsyncMock,
    ) -> None:
        """The database drop and the broker cancel are independent: a failure in the first must
        not leave an executing run uncancelled, and neither failure may escape the handler."""
        thread_id = "t"
        run_id = str(uuid4())
        request = RunCreate(assistant_id="test-assistant", input={})

        with (
            patch("aegra_api.api.runs.handle_event", new_callable=AsyncMock, return_value=None),
            patch("aegra_api.api.runs._prepare_run", new_callable=AsyncMock) as mock_prepare,
            patch("aegra_api.api.runs.streaming_service.stream_run_execution", return_value=_single_event_stream()),
            patch("aegra_api.api.runs.broker_manager.request_cancel", new_callable=AsyncMock) as mock_cancel,
            patch(
                "aegra_api.api.runs.cancel_queued_run_by_id",
                new_callable=AsyncMock,
                side_effect=SQLAlchemyError("db down"),
            ),
            patch("aegra_api.api.runs._get_session_maker", return_value=_make_session_maker(mock_session)),
        ):
            mock_session.scalar.return_value = None
            mock_prepare.return_value = (run_id, MagicMock(), MagicMock())

            response = await create_and_stream_run(thread_id, request, mock_user)
            handler = response.client_close_handler_callable
            assert handler is not None

            await handler({"type": "http.disconnect"})  # must not raise

        mock_cancel.assert_awaited_once_with(run_id, "cancel")

    @pytest.mark.asyncio
    async def test_create_and_stream_run_invokes_create_run_auth_handler(
        self,
        mock_user: User,
        mock_session: AsyncMock,
    ) -> None:
        """The threads.create_run auth handler must fire for the stream endpoint.

        Regression for the silent skip: previously the streaming endpoint never
        dispatched ``@auth.on.threads.create_run``, so handler-based usage
        metering, throttling, or metadata injection silently no-op'd here.
        """
        thread_id = "t"
        run_id = str(uuid4())
        request = RunCreate(assistant_id="test-assistant", input={})

        with (
            patch("aegra_api.services.run_preparation.handle_event", new_callable=AsyncMock) as mock_handle,
            patch("aegra_api.api.runs._prepare_run", new_callable=AsyncMock) as mock_prepare,
            patch("aegra_api.api.runs.streaming_service.stream_run_execution", return_value=_single_event_stream()),
            patch("aegra_api.api.runs._get_session_maker", return_value=_make_session_maker(mock_session)),
        ):
            mock_session.scalar.return_value = None  # new thread passes ownership check
            mock_handle.return_value = None  # default-allow
            mock_prepare.return_value = (run_id, MagicMock(), MagicMock())

            response = await create_and_stream_run(thread_id, request, mock_user)

        assert response.status_code == 200
        # Two events per run creation: threads.create_run, then assistants.read
        # for the assistant the run uses.
        assert mock_handle.await_count == 2
        ctx, value = mock_handle.await_args_list[0].args
        assert ctx.resource == "threads"
        assert ctx.action == "create_run"
        assert value["thread_id"] == thread_id
        ctx, value = mock_handle.await_args_list[1].args
        assert ctx.resource == "assistants"
        assert ctx.action == "read"
        assert value["assistant_id"] == "test-assistant"

    @pytest.mark.asyncio
    async def test_create_and_stream_run_auth_handler_denies_with_403(
        self,
        mock_user: User,
        mock_session: AsyncMock,
    ) -> None:
        """A create_run handler that denies must abort the stream before run prep."""
        thread_id = "t"
        request = RunCreate(assistant_id="test-assistant", input={})

        with (
            patch("aegra_api.services.run_preparation.handle_event", new_callable=AsyncMock) as mock_handle,
            patch("aegra_api.api.runs._prepare_run", new_callable=AsyncMock) as mock_prepare,
            patch("aegra_api.api.runs._get_session_maker", return_value=_make_session_maker(mock_session)),
            pytest.raises(HTTPException) as exc,
        ):
            mock_session.scalar.return_value = None
            mock_handle.side_effect = HTTPException(status_code=403, detail="forbidden")

            await create_and_stream_run(thread_id, request, mock_user)

        assert exc.value.status_code == 403
        assert exc.value.detail == "forbidden"
        mock_prepare.assert_not_called()  # never reached run creation

    @pytest.mark.asyncio
    async def test_create_and_stream_run_auth_handler_merges_config_context(
        self,
        mock_user: User,
        mock_session: AsyncMock,
    ) -> None:
        """Handler-returned config/context overrides merge into the run request."""
        thread_id = "t"
        run_id = str(uuid4())
        request = RunCreate(
            assistant_id="test-assistant",
            input={},
            config={"original": "kept"},
            context={"orig_ctx": "kept"},
        )

        with (
            patch("aegra_api.services.run_preparation.handle_event", new_callable=AsyncMock) as mock_handle,
            patch("aegra_api.api.runs._prepare_run", new_callable=AsyncMock) as mock_prepare,
            patch("aegra_api.api.runs.streaming_service.stream_run_execution", return_value=_single_event_stream()),
            patch("aegra_api.api.runs._get_session_maker", return_value=_make_session_maker(mock_session)),
        ):
            mock_session.scalar.return_value = None
            mock_handle.side_effect = lambda ctx, _v: (
                {"config": {"injected": True}, "context": {"injected_ctx": 2}} if ctx.action == "create_run" else None
            )
            mock_prepare.return_value = (run_id, MagicMock(), MagicMock())

            response = await create_and_stream_run(thread_id, request, mock_user)

        assert response.status_code == 200
        # Originals preserved, handler overrides merged on top.
        assert request.config == {"original": "kept", "injected": True}
        assert request.context == {"orig_ctx": "kept", "injected_ctx": 2}
        # Merged request reached run preparation.
        assert mock_prepare.call_args[0][2] is request

    @pytest.mark.asyncio
    async def test_stream_run_success(self, mock_user: User, mock_session: AsyncMock) -> None:
        """Test reconnecting to existing run stream."""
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
            patch("aegra_api.api.runs.streaming_service.stream_run_execution") as mock_stream_exec,
            patch("aegra_api.api.runs._get_session_maker", return_value=_make_session_maker(mock_session)),
        ):
            # Mock generator
            async def mock_generator() -> AsyncGenerator:
                yield "data"

            mock_stream_exec.return_value = mock_generator()

            response = await stream_run(
                thread_id,
                run_id,
                last_event_id="evt-1",
                user=mock_user,
            )

            assert response.status_code == 200
            mock_stream_exec.assert_called_once()
            # Verify passed params
            call_args = mock_stream_exec.call_args
            # First arg is run object, second is last_event_id
            assert call_args[0][0].run_id == run_id
            assert call_args[0][1] == "evt-1"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "run_status,last_event_id",
        [
            ("running", None),  # active branch
            ("success", None),  # terminal branch
        ],
    )
    async def test_stream_run_never_wires_close_handler(
        self,
        mock_user: User,
        mock_session: AsyncMock,
        run_status: str,
        last_event_id: str | None,
    ) -> None:
        """``stream_run`` (reconnect) must never wire ``client_close_handler_callable``.

        The endpoint is a reconnect-style join: multiple clients can attach
        to the same run. A single client disconnecting must NOT cancel the
        shared run — hence the endpoint deliberately omits the close handler.
        Covers both the terminal branch (early return with ``end`` event) and
        the active branch (live streaming via broker).
        """
        thread_id = "test-thread"
        run_id = "run-42"

        run_orm = RunORM(
            run_id=run_id,
            thread_id=thread_id,
            assistant_id="agent",
            user_id=mock_user.identity,
            status=run_status,
            input={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
        mock_session.scalar.return_value = run_orm

        async def _fake_stream() -> AsyncGenerator:
            yield "data"

        with (
            patch(
                "aegra_api.api.runs.streaming_service.stream_run_execution",
                return_value=_fake_stream(),
            ),
            patch("aegra_api.api.runs._get_session_maker", return_value=_make_session_maker(mock_session)),
        ):
            response = await stream_run(
                thread_id,
                run_id,
                last_event_id=last_event_id,
                user=mock_user,
            )

        assert response.client_close_handler_callable is None

    @pytest.mark.asyncio
    async def test_stream_run_not_found(self, mock_user: User, mock_session: AsyncMock) -> None:
        """Test streaming non-existent run."""
        mock_session.scalar.return_value = None

        with (
            patch("aegra_api.api.runs._get_session_maker", return_value=_make_session_maker(mock_session)),
            pytest.raises(HTTPException) as exc,
        ):
            await stream_run("t", "r", user=mock_user)

        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_execute_run_async_error_handling(self, mock_user: User, mock_session: AsyncMock) -> None:
        """Test that errors during streaming are properly caught and sent to broker"""
        from aegra_api.models.run_job import RunExecution, RunIdentity, RunJob
        from aegra_api.services.broker import RunBroker, broker_manager
        from aegra_api.services.run_executor import execute_run as execute_run_async

        run_id = str(uuid4())
        thread_id = str(uuid4())
        graph_id = "test-graph"

        # Create broker to capture events
        broker = RunBroker(run_id)
        broker_manager._brokers[run_id] = broker

        async def failing_stream():
            """Stream that raises error immediately"""
            yield ("values", {"test": "data"})
            raise ValueError("Test error during streaming")

        with (
            patch("aegra_api.services.run_executor.get_langgraph_service") as mock_lg_service,
            patch(
                "aegra_api.services.run_executor.stream_graph_events",
                return_value=failing_stream(),
            ),
            patch("aegra_api.services.run_executor.start_run", new_callable=AsyncMock, return_value=True),
            patch("aegra_api.services.run_executor.finalize_run", new_callable=AsyncMock, return_value=True),
        ):
            mock_graph = MagicMock()
            mock_lg_service.return_value.get_graph.return_value.__aenter__ = AsyncMock(return_value=mock_graph)
            mock_lg_service.return_value.get_graph.return_value.__aexit__ = AsyncMock(return_value=None)

            job = RunJob(
                identity=RunIdentity(run_id=run_id, thread_id=thread_id, graph_id=graph_id),
                user=mock_user,
                execution=RunExecution(
                    input_data={},
                    config={},
                    context={},
                    stream_mode=["values"],
                ),
            )

            # Error is handled internally (no re-raise from background tasks)
            await execute_run_async(job)

            # Verify error event was sent to broker
            events = []
            try:
                async for event_id, raw_event in broker.aiter():
                    events.append((event_id, raw_event))
                    if len(events) >= 5:
                        break
            except Exception:
                pass

            # Should have error event
            error_events = [evt for _, evt in events if isinstance(evt, tuple) and evt[0] == "error"]
            assert len(error_events) > 0, "Error event should be sent to broker"

            error_event = error_events[0]
            assert error_event[0] == "error"
            assert error_event[1]["error"] == "ValueError"
            assert error_event[1]["message"] == "ValueError: execution failed"
