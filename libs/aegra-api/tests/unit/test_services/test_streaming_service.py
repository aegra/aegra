"""Unit tests for streaming_service module"""

from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aegra_api.models import Run, User
from aegra_api.models.run_job import RunIdentity, RunJob
from aegra_api.services.broker import BrokerManager
from aegra_api.services.streaming_service import StreamingService


@pytest.mark.asyncio
class TestStreamingService:
    """Test StreamingService class"""

    async def test_put_and_cancel_preserve_event_ids_and_skip_repeat_cancel(self) -> None:
        manager = BrokerManager()
        service = StreamingService()
        with patch("aegra_api.services.streaming_service.broker_manager", manager):
            job = RunJob(
                identity=RunIdentity(run_id="run", thread_id="thread", graph_id="graph"), user=User(identity="user")
            )
            publish = service.publisher(job, attempt=None)
            await publish(("values", {"a": 1}))
            await service.signal_run_cancelled("run")
            await service.signal_run_cancelled("run")
        broker = manager.get_or_create_broker("run")
        assert broker.is_finished()
        assert await broker.replay(None) == [
            ("run_event_1", ("values", {"a": 1})),
            ("run_event_2", ("end", {"status": "interrupted"})),
        ]

    @pytest.mark.parametrize("error_type", [None, "ValueError"])
    async def test_run_error_and_end_are_adjacent_and_close_the_stream(self, error_type: str | None) -> None:
        manager = BrokerManager()
        service = StreamingService()
        with patch("aegra_api.services.streaming_service.broker_manager", manager):
            if error_type:
                await service.signal_run_error("run", "failed", error_type)
            else:
                await service.signal_run_error("run", "failed")
            await service.signal_run_error("run", "duplicate")
        broker = manager.get_or_create_broker("run")
        assert broker.is_finished()
        assert await broker.replay(None) == [
            ("run_event_1", ("error", {"error": error_type or "Error", "message": "failed"})),
            ("run_event_2", ("end", {"status": "error"})),
        ]

    async def test_stream_run_execution(self) -> None:
        """Test overall streaming execution with replay + live"""
        service = StreamingService()
        run = Run(
            run_id="run-123",
            status="running",
            user_id="user-1",
            thread_id="thread-1",
            assistant_id="agent",
            input={"message": "hello"},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = False
        # Replay returns 2 stored events
        mock_broker.replay = AsyncMock(
            return_value=[
                ("run-123_event_1", ("values", {"a": 1})),
                ("run-123_event_2", ("values", {"a": 2})),
            ]
        )

        async def mock_aiter() -> AsyncGenerator[tuple[str, Any], None]:
            yield "run-123_event_3", ("values", {"a": 3})
            yield "run-123_event_4", ("end", {"status": "success"})

        mock_broker.aiter = mock_aiter

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker
            mock_manager.get_broker.return_value = mock_broker
            service._convert_raw_to_sse = AsyncMock(side_effect=["sse1", "sse2", "sse3", "sse4"])  # type: ignore[assignment]

            events: list[str] = []
            async for event in service.stream_run_execution(run):
                events.append(event)

            assert len(events) == 4
            assert events == ["sse1", "sse2", "sse3", "sse4"]
            mock_broker.replay.assert_awaited_with(None)

    async def test_stream_run_execution_with_last_id(self) -> None:
        """Test streaming with last_event_id resume"""
        service = StreamingService()
        run = Run(
            run_id="run-123",
            status="running",
            user_id="user-1",
            thread_id="thread-1",
            assistant_id="agent",
            input={"message": "hello"},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
        last_id = "run-123_event_5"

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = False
        mock_broker.replay = AsyncMock(return_value=[])

        async def mock_aiter() -> AsyncGenerator[tuple[str, Any], None]:
            if False:
                yield

        mock_broker.aiter = mock_aiter

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker
            mock_manager.get_broker.return_value = mock_broker

            async for _ in service.stream_run_execution(run, last_event_id=last_id):
                pass

            # Should replay from last_id
            mock_broker.replay.assert_awaited_with(last_id)

    async def test_stream_skips_already_replayed_events(self) -> None:
        """Test that live events with sequence <= last replayed are skipped"""
        service = StreamingService()
        run = Run(
            run_id="run-123",
            status="running",
            user_id="user-1",
            thread_id="thread-1",
            assistant_id="agent",
            input={"message": "hello"},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = False
        mock_broker.replay = AsyncMock(return_value=[])

        async def mock_aiter() -> AsyncGenerator[tuple[str, Any], None]:
            # Event with sequence 3 should be skipped (last_event_id was event_5)
            yield "run-123_event_3", ("values", {"should": "skip"})
            yield "run-123_event_6", ("values", {"should": "include"})
            yield "run-123_event_7", ("end", {"status": "success"})

        mock_broker.aiter = mock_aiter

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker
            mock_manager.get_broker.return_value = mock_broker
            service._convert_raw_to_sse = AsyncMock(side_effect=["sse6", "sse7"])  # type: ignore[assignment]

            events: list[str] = []
            async for event in service.stream_run_execution(run, last_event_id="run-123_event_5"):
                events.append(event)

            # Only events after sequence 5 should be included
            assert len(events) == 2
            assert events == ["sse6", "sse7"]

    async def test_stream_deduplicates_replay_and_live_overlap(self) -> None:
        """Test that events replayed on reconnect and then re-emitted live are deduplicated.

        Simulates: client saw events 1-4, reconnects with last_event_id=event_4,
        replay returns events 5-6, live stream re-emits event_6 (overlap) plus new events.
        Event_6 should NOT be duplicated in the output.
        """
        service = StreamingService()
        run = Run(
            run_id="run-123",
            status="running",
            user_id="user-1",
            thread_id="thread-1",
            assistant_id="agent",
            input={"message": "hello"},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = False
        # Replay returns events after event_4 (the last_event_id)
        mock_broker.replay = AsyncMock(
            return_value=[
                ("run-123_event_5", ("values", {"a": 5})),
                ("run-123_event_6", ("values", {"a": 6})),
            ]
        )

        async def mock_aiter() -> AsyncGenerator[tuple[str, Any], None]:
            # Live stream re-emits event_6 (overlap) plus new events
            yield "run-123_event_6", ("values", {"a": 6})
            yield "run-123_event_7", ("values", {"a": 7})
            yield "run-123_event_8", ("end", {"status": "success"})

        mock_broker.aiter = mock_aiter

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker
            mock_manager.get_broker.return_value = mock_broker
            # Only 4 convert calls expected (event_6 skipped in live)
            service._convert_raw_to_sse = AsyncMock(  # type: ignore[assignment]
                side_effect=["sse5", "sse6", "sse7", "sse8"]
            )

            events: list[str] = []
            async for event in service.stream_run_execution(run, last_event_id="run-123_event_4"):
                events.append(event)

            # Should get replay (5, 6) + live (7, 8) — event_6 NOT duplicated
            assert len(events) == 4
            assert events == ["sse5", "sse6", "sse7", "sse8"]

    async def test_interrupt_run_delegates_to_broker_manager(self) -> None:
        """Test run interruption delegates to broker_manager"""
        service = StreamingService()
        run_id = "run-123"

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_bm:
            mock_bm.request_cancel = AsyncMock()
            success = await service.interrupt_run(run_id)

            assert success is True
            mock_bm.request_cancel.assert_awaited_once_with(run_id, "interrupt", emit_end_event=True)

    async def test_cancel_run_delegates_to_broker_manager(self) -> None:
        """Test run cancellation delegates to broker_manager"""
        service = StreamingService()
        run_id = "run-123"

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_bm:
            mock_bm.request_cancel = AsyncMock()
            success = await service.cancel_run(run_id)

            assert success is True
            mock_bm.request_cancel.assert_awaited_once_with(run_id, "cancel", emit_end_event=True)

    async def test_is_run_streaming(self) -> None:
        """Test fetching if run is streaming"""
        service = StreamingService()

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = False

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_broker.return_value = mock_broker
            assert service.is_run_streaming("run-1") is True

            mock_broker.is_finished.return_value = True
            assert service.is_run_streaming("run-1") is False

            mock_manager.get_broker.return_value = None
            assert service.is_run_streaming("run-1") is False

    @pytest.mark.asyncio
    async def test_cleanup_run(self) -> None:
        """Test run cleanup"""
        service = StreamingService()
        run_id = "run-123"

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            await service.cleanup_run(run_id)
            mock_manager.cleanup_broker.assert_called_with(run_id)
