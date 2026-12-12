"""Streaming service for orchestrating SSE streaming."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from functools import partial
from typing import Any

import structlog

from aegra_api.core.active_runs import RunAttempt
from aegra_api.core.sse import create_error_event
from aegra_api.models import Run
from aegra_api.models.run_job import RunJob
from aegra_api.services.broker import broker_manager
from aegra_api.services.event_converter import EventConverter
from aegra_api.utils import extract_event_sequence

logger = structlog.getLogger(__name__)


class StreamingService:
    """Service to handle SSE streaming orchestration.

    Events flow through the broker which handles both live broadcast
    and replay storage. No separate event store needed.
    """

    def __init__(self) -> None:
        self.event_converter = EventConverter()

    def publisher(self, job: RunJob, *, attempt: RunAttempt | None) -> Callable[[tuple[str, Any]], Awaitable[None]]:
        """Bind the run identity once. The broker still checks each event's authority."""
        return partial(
            broker_manager.publish,
            job.identity.run_id,
            attempt=attempt,
            thread_id=job.identity.thread_id,
            user_id=job.user.identity,
        )

    async def signal_run_cancelled(self, run_id: str) -> None:
        await broker_manager.finish(run_id, "interrupted")

    async def signal_run_error(self, run_id: str, error_message: str, error_type: str = "Error") -> None:
        await broker_manager.finish(run_id, "error", error={"error": error_type, "message": error_message})

    async def stream_run_execution(
        self,
        run: Run,
        last_event_id: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream run execution with unified producer-consumer pattern.

        Cancellation on client disconnect is handled at the transport layer
        via ``EventSourceResponse(client_close_handler_callable=...)`` — the
        generator only propagates ``CancelledError`` cleanup without side
        effects on the broker.
        """
        run_id = run.run_id
        try:
            # Replay stored events first
            last_sent_sequence = 0
            if last_event_id:
                last_sent_sequence = extract_event_sequence(last_event_id)

            async for event_id, sse_event in self._replay_stored_events(run_id, last_event_id):
                # Track the highest replayed sequence for live dedup
                replayed_seq = extract_event_sequence(event_id)
                if replayed_seq > last_sent_sequence:
                    last_sent_sequence = replayed_seq
                yield sse_event

            # Stream live events if run is still active
            async for sse_event in self._stream_live_events(run, last_sent_sequence):
                yield sse_event

        except asyncio.CancelledError:
            logger.debug(f"Stream cancelled for run {run_id}")
            raise
        except Exception as e:
            # Swallow rather than re-raise: this is the SSE producer for
            # an active connection. Re-raising would surface a 500 mid-
            # stream, which clients can't reconnect to. We instead emit a
            # structured error event so consumers can react cleanly.
            # str(e) is suppressed on the wire because Python exception
            # messages can leak file paths, internal IDs, and frame hints.
            logger.exception("stream execution failed", run_id=run_id)
            yield create_error_event({"error": type(e).__name__, "message": "execution failed"})

    async def _replay_stored_events(self, run_id: str, last_event_id: str | None) -> AsyncIterator[tuple[str, str]]:
        """Replay stored events from the broker's replay buffer.

        Yields (event_id, sse_event) tuples so the caller can track
        the highest replayed sequence for live deduplication.
        """
        broker = broker_manager.get_or_create_broker(run_id)
        stored_events = await broker.replay(last_event_id)

        for event_id, raw_event in stored_events:
            sse_event = await self._convert_raw_to_sse(event_id, raw_event)
            if sse_event:
                yield event_id, sse_event

    async def _stream_live_events(self, run: Run, last_sent_sequence: int) -> AsyncIterator[str]:
        """Stream live events from broker."""
        run_id = run.run_id
        broker = broker_manager.get_broker(run_id)

        # If run is in a terminal state and broker is either missing or finished,
        # there are no live events to stream. Using get_broker (not get_or_create)
        # avoids creating a blank broker that would hang forever in aiter().
        if run.status in ["success", "error", "interrupted"] and (broker is None or broker.is_finished()):
            return

        if broker is None:
            broker = broker_manager.get_or_create_broker(run_id)

        async for event_id, raw_event in broker.aiter():
            # Skip duplicates that were already replayed
            current_sequence = extract_event_sequence(event_id)
            if current_sequence <= last_sent_sequence:
                continue

            sse_event = await self._convert_raw_to_sse(event_id, raw_event)
            if sse_event:
                yield sse_event
                last_sent_sequence = current_sequence

    async def interrupt_run(self, run_id: str, *, emit_end_event: bool = True) -> bool:
        """Interrupt a running execution.

        Delegates to broker_manager for cross-instance support via Redis pub/sub.
        """
        try:
            await broker_manager.request_cancel(run_id, "interrupt", emit_end_event=emit_end_event)
            return True
        except Exception as e:
            logger.error(f"Error interrupting run {run_id}: {e}")
            return False

    async def cancel_run(self, run_id: str, *, emit_end_event: bool = True) -> bool:
        """Cancel a pending or running execution.

        Delegates to broker_manager for cross-instance support via Redis pub/sub.
        """
        try:
            await broker_manager.request_cancel(run_id, "cancel", emit_end_event=emit_end_event)
            return True
        except Exception as e:
            logger.error(f"Error cancelling run {run_id}: {e}")
            return False

    def is_run_streaming(self, run_id: str) -> bool:
        """Check if run is currently active (has a broker)."""
        broker = broker_manager.get_broker(run_id)
        return broker is not None and not broker.is_finished()

    async def cleanup_run(self, run_id: str) -> None:
        """Clean up streaming resources for a run."""
        broker_manager.cleanup_broker(run_id)

    async def _convert_raw_to_sse(self, event_id: str, raw_event: Any) -> str | None:
        """Convert a raw event from broker to SSE format."""
        return self.event_converter.convert_raw_to_sse(event_id, raw_event)


# Global streaming service instance
streaming_service = StreamingService()
