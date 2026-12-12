"""Best-effort notifications for the actor that committed the terminal run state."""

import structlog

from aegra_api.core.redis_manager import redis_manager
from aegra_api.services.broker import broker_manager
from aegra_api.services.streaming_service import streaming_service
from aegra_api.settings import settings

logger = structlog.getLogger(__name__)


async def notify_run_completed(run_id: str, status: str, *, error_type: str | None = None) -> None:
    """Never expose raw exception text or let a failed publish hide the database result."""
    try:
        if status == "error":
            kind = error_type or "Error"
            await streaming_service.signal_run_error(run_id, f"{kind}: execution failed", kind)
        elif status == "interrupted":
            await streaming_service.signal_run_cancelled(run_id)
        else:
            await _signal_end_event(run_id, status)
    except Exception:
        logger.warning("Terminal event failed after database commit", run_id=run_id, exc_info=True)
    finally:
        await streaming_service.cleanup_run(run_id)
        await _signal_run_done(run_id)


async def _signal_end_event(run_id: str, status: str) -> None:
    broker = broker_manager.get_or_create_broker(run_id)
    if broker.is_finished():
        return

    event_id = await broker_manager.allocate_event_id(run_id)
    await broker.put(event_id, ("end", {"status": status}))


# ------------------------------------------------------------------
# Done signal (Redis key for fast completion polling)
# ------------------------------------------------------------------

_DONE_KEY_TTL_SECONDS = 3600


async def _signal_run_done(run_id: str) -> None:
    """Set a Redis key indicating the run has finished.

    WorkerExecutor.wait_for_completion polls this key instead of
    subscribing to the broker's event channel. Simpler, no subscription
    race, no message parsing. Falls back silently if Redis unavailable.
    """
    try:
        client = redis_manager.get_client()
        done_key = f"{settings.redis.REDIS_CHANNEL_PREFIX}done:{run_id}"
        await client.set(done_key, "1", ex=_DONE_KEY_TTL_SECONDS)
    except Exception:
        logger.debug("Redis done-key set failed (non-critical)", run_id=run_id)
