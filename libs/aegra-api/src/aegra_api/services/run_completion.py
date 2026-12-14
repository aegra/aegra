"""Best-effort notifications for the actor that committed the terminal run state."""

import asyncio

import structlog
from redis import RedisError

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
            await broker_manager.finish(run_id, status)
    except (RedisError, OSError) as exc:
        logger.warning("Terminal event failed after database commit", run_id=run_id, error_type=type(exc).__name__)
    finally:
        await streaming_service.cleanup_run(run_id)
        await _signal_run_done(run_id)


# ------------------------------------------------------------------
# Done signal (Redis key for fast completion polling)
# ------------------------------------------------------------------

_DONE_KEY_TTL_SECONDS = 3600
_DONE_KEY_TIMEOUT_SECONDS = 5.0


async def _signal_run_done(run_id: str) -> None:
    """Set a Redis key indicating the run has finished.

    WorkerExecutor.wait_for_completion polls this key instead of
    subscribing to the broker's event channel. Simpler, no subscription
    race, no message parsing. Falls back silently if Redis unavailable.
    """
    try:
        client = redis_manager.get_client()
    except RuntimeError:
        logger.debug("Redis not initialized for completion signal", run_id=run_id)
        return
    try:
        done_key = f"{settings.redis.REDIS_CHANNEL_PREFIX}done:{run_id}"
        async with asyncio.timeout(_DONE_KEY_TIMEOUT_SECONDS):
            await client.set(done_key, "1", ex=_DONE_KEY_TTL_SECONDS)
    except (RedisError, OSError) as exc:
        logger.debug("Redis done-key set failed", run_id=run_id, error_type=type(exc).__name__)
