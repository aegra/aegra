"""Unit tests for streaming_service module"""

import asyncio
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aegra_api.core.sse import create_end_event
from aegra_api.models import Run
from aegra_api.services.streaming_service import StreamingService


@pytest.mark.asyncio
class TestStreamingService:
    """Test StreamingService class"""

    async def test_next_event_counter(self) -> None:
        """Test event counter update logic"""
        service = StreamingService()
        run_id = "run-123"

        # Initial counter
        count = service._next_event_counter(run_id, "run-123_event_5")
        assert count == 5
        assert service.event_counters[run_id] == 5

        # Lower counter should be ignored
        count = service._next_event_counter(run_id, "run-123_event_3")
        assert count == 5
        assert service.event_counters[run_id] == 5

        # Higher counter should update
        count = service._next_event_counter(run_id, "run-123_event_10")
        assert count == 10
        assert service.event_counters[run_id] == 10

        # Malformed event id should handle gracefully
        count = service._next_event_counter(run_id, "invalid")
        assert count == 10  # Should remain unchanged

    async def test_put_to_broker(self) -> None:
        """Test putting event to broker"""
        service = StreamingService()
        run_id = "run-123"
        event_id = "run-123_event_1"
        raw_event = {"data": "test"}

        mock_broker = AsyncMock()

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker

            await service.put_to_broker(run_id, event_id, raw_event)

            mock_manager.get_or_create_broker.assert_called_with(run_id)
            mock_broker.put.assert_awaited_with(event_id, raw_event)
            assert service.event_counters[run_id] == 1

    async def test_signal_run_cancelled(self) -> None:
        """Test signalling run cancellation"""
        service = StreamingService()
        run_id = "run-123"

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = False
        mock_broker.put = AsyncMock()

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker
            mock_manager.allocate_event_id = AsyncMock(return_value="run-123_event_1")

            await service.signal_run_cancelled(run_id)

            # Should put end event
            mock_broker.put.assert_awaited()
            args = mock_broker.put.call_args
            assert args[0][1] == ("end", {"status": "interrupted"})

            # Should cleanup broker
            mock_manager.cleanup_broker.assert_called_with(run_id)

    async def test_signal_run_cancelled_skips_when_finished(self) -> None:
        """Test that signal_run_cancelled is a no-op when broker is finished"""
        service = StreamingService()

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = True

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker

            await service.signal_run_cancelled("run-123")

            mock_manager.cleanup_broker.assert_not_called()

    async def test_signal_run_error(self) -> None:
        """Test signalling run error sends error event then end event"""
        service = StreamingService()
        run_id = "run-123"
        error_msg = "Something went wrong"
        error_type = "ValueError"

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = False
        mock_broker.put = AsyncMock()

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker
            mock_manager.allocate_event_id = AsyncMock(side_effect=["run-123_event_1", "run-123_event_2"])

            await service.signal_run_error(run_id, error_msg, error_type)

            # Should put error event first, then end event
            assert mock_broker.put.await_count == 2
            call_args_list = mock_broker.put.call_args_list

            # First call should be error event
            first_call = call_args_list[0]
            event_type_val, event_data = first_call[0][1]
            assert event_type_val == "error"
            assert event_data["error"] == error_type
            assert event_data["message"] == error_msg

            # Second call should be end event
            second_call = call_args_list[1]
            end_type, end_data = second_call[0][1]
            assert end_type == "end"
            assert end_data["status"] == "error"

            # Should cleanup broker
            mock_manager.cleanup_broker.assert_called_with(run_id)

    async def test_signal_run_error_skips_when_finished(self) -> None:
        """Test that signal_run_error is a no-op when broker is finished"""
        service = StreamingService()

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = True

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker

            await service.signal_run_error("run-123", "error msg")

            mock_manager.cleanup_broker.assert_not_called()

    async def test_signal_run_error_default_type(self) -> None:
        """Test signal_run_error with default error type"""
        service = StreamingService()
        run_id = "run-123"
        error_msg = "Generic error"

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = False
        mock_broker.put = AsyncMock()

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker
            mock_manager.allocate_event_id = AsyncMock(side_effect=["run-123_event_1", "run-123_event_2"])

            await service.signal_run_error(run_id, error_msg)

            call_args = mock_broker.put.call_args_list[0]
            event_type_val, event_data = call_args[0][1]
            assert event_type_val == "error"
            assert event_data["error"] == "Error"
            assert event_data["message"] == error_msg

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

    @pytest.mark.parametrize("status", ["success", "error", "timeout", "interrupted"])
    async def test_reconnect_to_terminal_run_ends_after_replay(self, status: str) -> None:
        """Replay can leave a blank, unfinished broker behind; a terminal run must not wait on it."""
        service = StreamingService()
        run = Run(
            run_id="run-123",
            status=status,
            user_id="user-1",
            thread_id="thread-1",
            assistant_id="agent",
            input={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
        never_set = asyncio.Event()

        async def blocking_aiter() -> AsyncGenerator[tuple[str, Any], None]:
            await never_set.wait()
            yield "run-123_event_9", ("end", {"status": status})

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = False
        mock_broker.replay = AsyncMock(return_value=[("run-123_event_5", ("values", {"a": 5}))])
        mock_broker.aiter = blocking_aiter

        with (
            patch("aegra_api.services.streaming_service.broker_manager") as mock_manager,
            patch("aegra_api.services.streaming_service._FINISHED_RUN_EVENT_GRACE_SECS", 0.05),
            patch.object(service, "_convert_raw_to_sse", AsyncMock(return_value="sse5")),
        ):
            mock_manager.get_or_create_broker.return_value = mock_broker
            mock_manager.get_broker.return_value = mock_broker

            async with asyncio.timeout(2):
                events = [event async for event in service.stream_run_execution(run, last_event_id="run-123_event_4")]

        assert events == ["sse5", create_end_event(status=status)]

    async def test_reconnect_right_after_a_failure_still_gets_the_final_events(self) -> None:
        """The error status is committed before its error and end events are published; a reconnect in between gets them."""
        service = StreamingService()
        run = Run(
            run_id="run-123",
            status="error",
            user_id="user-1",
            thread_id="thread-1",
            assistant_id="agent",
            input={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        async def late_final_events() -> AsyncGenerator[tuple[str, Any], None]:
            await asyncio.sleep(0.01)
            yield "run-123_event_6", ("error", {"error": "ValueError", "message": "boom"})
            yield "run-123_event_7", ("end", {"status": "error"})

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = False
        mock_broker.replay = AsyncMock(return_value=[])
        mock_broker.aiter = late_final_events

        with (
            patch("aegra_api.services.streaming_service.broker_manager") as mock_manager,
            patch.object(service, "_convert_raw_to_sse", AsyncMock(side_effect=["sse-error", "sse-end"])),
        ):
            mock_manager.get_or_create_broker.return_value = mock_broker
            mock_manager.get_broker.return_value = mock_broker

            async with asyncio.timeout(2):
                events = [event async for event in service.stream_run_execution(run, last_event_id="run-123_event_5")]

        assert events == ["sse-error", "sse-end"]

    async def test_reconnect_to_finished_run_without_a_live_broker_ends_at_once(self) -> None:
        service = StreamingService()
        run = Run(
            run_id="run-123",
            status="timeout",
            user_id="user-1",
            thread_id="thread-1",
            assistant_id="agent",
            input={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
        mock_broker = MagicMock()
        mock_broker.replay = AsyncMock(return_value=[])

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker
            mock_manager.get_broker.return_value = None

            events = [event async for event in service.stream_run_execution(run, last_event_id="run-123_event_5")]

        assert events == []
        mock_broker.aiter.assert_not_called()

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

    async def test_stream_delivers_earlier_recovered_event_after_later_live_event(self) -> None:
        """An event missed on live pub/sub and recovered at terminal replay is not dropped."""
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
        mock_broker.replay = AsyncMock(return_value=[("run-123_event_1", ("values", {"n": 1}))])

        async def mock_aiter() -> AsyncGenerator[tuple[str, Any], None]:
            # Event 3 arrives live while event 2 failed live publish; terminal recovery yields event 2 + end.
            yield "run-123_event_3", ("values", {"n": 3})
            yield "run-123_event_3", ("values", {"n": 3})  # duplicate live delivery still skipped
            yield "run-123_event_2", ("values", {"n": 2})
            yield "run-123_event_4", ("end", {"status": "success"})

        mock_broker.aiter = mock_aiter

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker
            mock_manager.get_broker.return_value = mock_broker
            service._convert_raw_to_sse = AsyncMock(  # type: ignore[assignment]
                side_effect=lambda eid, _raw: f"sse:{eid}"
            )

            events = [event async for event in service.stream_run_execution(run)]

        assert events == [
            "sse:run-123_event_1",
            "sse:run-123_event_3",
            "sse:run-123_event_2",
            "sse:run-123_event_4",
        ]

    async def test_stream_live_dedup_window_eviction_preserves_replay_cutoff(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Evicting old live IDs does not raise the replay cutoff past an earlier gap."""
        monkeypatch.setattr("aegra_api.services.streaming_service._LIVE_DEDUP_WINDOW", 2)
        service = StreamingService()
        run = Run(
            run_id="run-123",
            status="running",
            user_id="user-1",
            thread_id="thread-1",
            assistant_id="agent",
            input={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = False
        mock_broker.replay = AsyncMock(return_value=[("run-123_event_1", ("values", {"n": 1}))])

        async def mock_aiter() -> AsyncGenerator[tuple[str, Any], None]:
            yield "run-123_event_3", ("values", {"n": 3})
            yield "run-123_event_4", ("values", {"n": 4})
            yield "run-123_event_5", ("values", {"n": 5})  # evicts event_3 from sent_ids
            yield "run-123_event_5", ("values", {"n": 5})  # duplicate in window still skipped
            yield "run-123_event_1", ("values", {"n": 1})  # already replayed still skipped
            yield "run-123_event_2", ("values", {"n": 2})  # earlier gap recovered after eviction
            yield "run-123_event_6", ("end", {"status": "success"})

        mock_broker.aiter = mock_aiter

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker
            mock_manager.get_broker.return_value = mock_broker
            service._convert_raw_to_sse = AsyncMock(  # type: ignore[assignment]
                side_effect=lambda eid, _raw: f"sse:{eid}"
            )

            events = [event async for event in service.stream_run_execution(run)]

        assert events == [
            "sse:run-123_event_1",
            "sse:run-123_event_3",
            "sse:run-123_event_4",
            "sse:run-123_event_5",
            "sse:run-123_event_2",
            "sse:run-123_event_6",
        ]

    async def test_stream_delivers_backfilled_gap_below_highest_initial_replay(self) -> None:
        """Initial replay [1, 3] must not drop backfilled event 2 when terminal recovery yields [1, 2, 3, 4]."""
        service = StreamingService()
        run = Run(
            run_id="run-123",
            status="running",
            user_id="user-1",
            thread_id="thread-1",
            assistant_id="agent",
            input={},
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = False
        mock_broker.replay = AsyncMock(
            return_value=[
                ("run-123_event_1", ("values", {"n": 1})),
                ("run-123_event_3", ("values", {"n": 3})),
            ]
        )

        async def mock_aiter() -> AsyncGenerator[tuple[str, Any], None]:
            yield "run-123_event_1", ("values", {"n": 1})
            yield "run-123_event_2", ("values", {"n": 2})
            yield "run-123_event_3", ("values", {"n": 3})
            yield "run-123_event_4", ("end", {"status": "success"})

        mock_broker.aiter = mock_aiter

        with patch("aegra_api.services.streaming_service.broker_manager") as mock_manager:
            mock_manager.get_or_create_broker.return_value = mock_broker
            mock_manager.get_broker.return_value = mock_broker
            service._convert_raw_to_sse = AsyncMock(  # type: ignore[assignment]
                side_effect=lambda eid, _raw: f"sse:{eid}"
            )

            events = [event async for event in service.stream_run_execution(run)]

        assert events == [
            "sse:run-123_event_1",
            "sse:run-123_event_3",
            "sse:run-123_event_2",
            "sse:run-123_event_4",
        ]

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

    async def test_cleanup_run_drops_the_event_counter(self) -> None:
        """The counter dict is global and unbounded; a finished run must leave no entry."""
        service = StreamingService()
        service.event_counters["run-123"] = 7

        with patch("aegra_api.services.streaming_service.broker_manager"):
            await service.cleanup_run("run-123")

        assert "run-123" not in service.event_counters
