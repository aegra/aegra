"""Redis-backed broker for multi-instance SSE streaming.

Uses Redis pub/sub for live event broadcast and Redis Lists for replay storage.
The replay buffer (Redis List) stores resumable events with a TTL so they
auto-expire without a cleanup loop. On reconnect, LRANGE fetches missed events.

Event sequence counters are stored as Redis INCR keys for O(1) cross-instance
access (instead of deriving from the replay buffer with O(N) LRANGE).
"""

import asyncio
import contextlib
import json
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from uuid import uuid4

import psycopg
import structlog
from redis import RedisError
from redis.commands.core import AsyncScript
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from aegra_api.core.active_runs import RunAttempt, active_attempts
from aegra_api.core.database import db_manager
from aegra_api.core.redis_manager import redis_manager
from aegra_api.core.serializers import GeneralSerializer
from aegra_api.models.enums import RunCancellationAction
from aegra_api.services.base_broker import REPLAY_RETENTION_SECONDS, BaseBrokerManager, BaseRunBroker
from aegra_api.settings import settings

logger = structlog.getLogger(__name__)

_serializer = GeneralSerializer()

# Every write refreshes the TTL, so the buffer expires this long after the last
# event, matching the in-memory post-completion window.
_REPLAY_TTL_SECONDS = REPLAY_RETENTION_SECONDS
# Max events in the replay buffer (prevents unbounded growth)
_REPLAY_MAX_EVENTS = 10_000

# Reconnect backoff for Redis pub/sub listeners
_BACKOFF_BASE = 0.5
_BACKOFF_MAX = 30.0
_BACKOFF_FACTOR = 2.0

_PUT_MAX_ATTEMPTS = 3
_PUBLICATION_TIMEOUT_SECONDS = 5.0
# Readers on other instances wait for the seal, so keep retrying while its replay buffer could still exist.
_RESEAL_WINDOW_SECONDS = REPLAY_RETENTION_SECONDS
_SUBSCRIBE_ACK_TIMEOUT_SECONDS = 5.0

# Initialization is a separate call before authorization. Include Redis time so
# even a transport retry of initialization after expiry gets a different identity.
_APPEND = """
local revision, cache, counter = KEYS[1], KEYS[2], KEYS[3]
local ttl, token = ARGV[1], ARGV[2]
local current = redis.call('GET', revision)
if #ARGV == 2 then
    if not current then
        current = token .. ':' .. table.concat(redis.call('TIME'), ':')
        redis.call('SET', revision, current, 'EX', ttl)
    end
    return current
end

-- The database winner can close any open or expired stream. Ordinary
-- events must still match the revision read before authorization.
local terminal = string.sub(token, 1, 1) == '!'
if not current and not terminal then return -1 end
local head = current and string.match(current, '^[^/]+') or ''
if head == token then return 1 end
if string.sub(head, 1, 1) == '!' then return -1 end
if not terminal and current ~= ARGV[3] then
    -- Only a different direct successor proves this token never won.
    -- A later revision can hide a lost reply. Never retry that event at a new revision.
    if string.match(current, '/(.+)$') == string.match(ARGV[3], '^[^/]+') then return 0 end
    return -2
end

local channel, prefix, limit = ARGV[4], ARGV[5], tonumber(ARGV[6])
redis.call('SET', revision, token .. '/' .. head, 'EX', ttl)
local messages = {}
for i = 7, #ARGV do
    local seq = redis.call('INCR', counter)
    messages[#messages+1] = '{"event_id":' .. cjson.encode(prefix .. seq) .. ',"payload":' .. ARGV[i] .. '}'
end
redis.call('EXPIRE', counter, ttl)
if limit > 0 then
    redis.call('RPUSH', cache, unpack(messages))
    redis.call('LTRIM', cache, -limit, -1)
    redis.call('EXPIRE', cache, ttl)
end
for _, message in ipairs(messages) do
    redis.call('PUBLISH', channel, message)
end
return 1
"""


def _serialize_payload(payload: Any) -> str:
    """Serialize an event payload to a JSON string for Redis transport."""
    return json.dumps(payload, default=_serializer.serialize)


def _deserialize_payload(raw: Any) -> Any:
    """Convert JSON-deserialized data back to expected Python types.

    Event payloads are tuples like ("values", {...}). JSON has no tuple type,
    so they arrive as lists. We convert top-level lists with a string first
    element back to tuples.
    """
    if isinstance(raw, list) and len(raw) >= 1 and isinstance(raw[0], str):
        return tuple(raw)
    return raw


def _backoff_delay(attempt: int) -> float:
    """Calculate exponential backoff delay with jitter."""
    delay = min(_BACKOFF_BASE * (_BACKOFF_FACTOR**attempt), _BACKOFF_MAX)
    jitter = random.uniform(0, delay * 0.25)  # noqa: S311  # nosec B311
    return delay + jitter


async def _commit_events(script: AsyncScript, keys: list[str], args: list[str | int]) -> int:
    """Retry ambiguous writes with exactly the same event identity and expected revision."""
    retry = 0
    while True:
        try:
            return await script(keys=keys, args=args)
        except (RedisConnectionError, RedisTimeoutError):
            retry += 1
            if retry == _PUT_MAX_ATTEMPTS:
                raise
            await asyncio.sleep(_backoff_delay(retry - 1))


class RedisRunBroker(BaseRunBroker):
    """Broker for a single run backed by Redis pub/sub + Redis Lists.

    Producer: RPUSH to list (replay buffer) + PUBLISH to channel (live).
    Consumer: LRANGE for replay, then SUBSCRIBE for live events.
    """

    def __init__(self, run_id: str, channel: str, cache_key: str, counter_key: str) -> None:
        self.run_id = run_id
        self._channel = channel
        self._cache_key = cache_key
        self._counter_key = counter_key
        self._finished = False
        self._revision_key = f"{channel}:revision"

    async def _append(
        self,
        payloads: list[tuple[str, Any]],
        *,
        authorize: Callable[[], Awaitable[bool]] | None,
        attempt: RunAttempt | None = None,
        resumable: bool = True,
    ) -> bool:
        """Return whether Redis confirmed the events, or for a terminal write that the stream is sealed."""
        if self._finished:
            return True
        return await self._write(payloads, authorize=authorize, attempt=attempt, resumable=resumable)

    async def _write(
        self,
        payloads: list[tuple[str, Any]],
        *,
        authorize: Callable[[], Awaitable[bool]] | None,
        attempt: RunAttempt | None = None,
        resumable: bool = True,
    ) -> bool:
        terminal = authorize is None
        script = redis_manager.get_client().register_script(_APPEND)
        keys = [self._revision_key, self._cache_key, self._counter_key]
        messages = [_serialize_payload(payload) for payload in payloads]
        remembered = attempt.stream_revision if attempt is not None else None
        if attempt is not None:
            attempt.stream_revision = None
        stage = "redis"
        try:
            async with asyncio.timeout(_PUBLICATION_TIMEOUT_SECONDS):
                for _ in range(2 if remembered else _PUT_MAX_ATTEMPTS):
                    current = remembered or ""
                    if authorize is not None:
                        if not current:
                            current = await script(keys=keys, args=[_REPLAY_TTL_SECONDS, uuid4().hex])
                        stage = "claim_check"
                        if current.startswith("!") or not await authorize():
                            return False
                        stage = "redis"
                    token = ("!" if terminal else "") + uuid4().hex
                    args: list[str | int] = [
                        _REPLAY_TTL_SECONDS,
                        token,
                        current,
                        self._channel,
                        f"{self.run_id}_event_",
                        _REPLAY_MAX_EVENTS if resumable else 0,
                        *messages,
                    ]
                    result = await _commit_events(script, keys, args)
                    if result == 0 or (remembered and result == -1):
                        remembered = None
                        continue
                    if result == 1 and attempt is not None:
                        attempt.stream_revision = f"{token}/{current.partition('/')[0]}"
                    # A terminal write is refused only when the stream is already sealed.
                    return result == 1 or terminal
            logger.warning("Stream event dropped after revision conflicts", run_id=self.run_id)
        except TimeoutError:
            logger.warning("Stream publication timed out", run_id=self.run_id, stage=stage)
        except RedisError:
            logger.warning("Stream write failed", run_id=self.run_id, exc_info=True)
        return False

    async def aiter(self) -> AsyncIterator[tuple[str, Any]]:
        attempt = 0
        last_id: str | None = None
        while True:
            try:
                async for event_id, payload in self._subscribe_and_listen(last_id):
                    last_id = event_id
                    attempt = 0
                    yield event_id, payload
                # Clean exit from _subscribe_and_listen (end event or finished)
                break
            except RedisError as e:
                attempt += 1
                delay = _backoff_delay(attempt)
                logger.warning(
                    f"Redis pub/sub error for run {self.run_id}, retrying in {delay:.1f}s: {e}",
                    attempt=attempt,
                )
                await asyncio.sleep(delay)

    async def _subscribe_and_listen(self, last_id: str | None) -> AsyncIterator[tuple[str, Any]]:
        """Subscribe to the channel and yield events until end or disconnect."""
        client = redis_manager.get_client()
        pubsub = client.pubsub()
        try:
            # Wait for SUBSCRIBE to take effect on its connection, then cover the
            # gap since the caller's replay. Both protocols deduplicate the overlap.
            await pubsub.subscribe(self._channel)
            ack = await pubsub.get_message(timeout=_SUBSCRIBE_ACK_TIMEOUT_SECONDS)
            if not ack or ack["type"] != "subscribe":
                raise RedisError("Missing subscription acknowledgment")
            overlap: set[str] = set()
            for event_id, payload in await self.replay(last_id):
                overlap.add(event_id)
                yield event_id, payload
                if isinstance(payload, tuple) and payload and payload[0] == "end":
                    self._finished = True
                    return

            last_yielded_event_id: str | None = None
            while True:
                message = await pubsub.get_message(
                    ignore_subscribe_messages=True,
                    timeout=0.5,
                )
                if message is None:
                    if self._finished:
                        break
                    continue

                if message["type"] != "message":
                    continue

                data = json.loads(message["data"])
                event_id: str = data["event_id"]

                if event_id in overlap or event_id == last_yielded_event_id:
                    continue
                overlap.clear()
                last_yielded_event_id = event_id

                payload = _deserialize_payload(data["payload"])

                yield event_id, payload

                if isinstance(payload, tuple) and len(payload) >= 1 and payload[0] == "end":
                    self._finished = True
                    break
        finally:
            await pubsub.unsubscribe(self._channel)
            await pubsub.aclose()

    async def replay(self, last_event_id: str | None) -> list[tuple[str, Any]]:
        try:
            client = redis_manager.get_client()
            raw_messages = await client.lrange(self._cache_key, 0, _REPLAY_MAX_EVENTS - 1)  # type: ignore[invalid-await]
        except RedisError as e:
            logger.error(f"Redis replay failed for run {self.run_id}: {e}")
            return []

        if not raw_messages:
            return []

        all_events: list[tuple[str, Any]] = []
        events_after: list[tuple[str, Any]] = []
        found_last = last_event_id is None
        prev_event_id: str | None = None
        for raw in raw_messages:
            data = json.loads(raw)
            event_id: str = data["event_id"]

            # Older workers may have retried a write that Redis already accepted.
            if event_id == prev_event_id:
                continue
            prev_event_id = event_id

            payload = _deserialize_payload(data["payload"])
            all_events.append((event_id, payload))

            if not found_last:
                if event_id == last_event_id:
                    found_last = True
                continue

            events_after.append((event_id, payload))

        # If last_event_id was not found in the buffer, return all events
        if not found_last:
            return all_events

        return events_after

    def mark_finished(self) -> None:
        self._finished = True
        logger.debug(f"Redis broker for run {self.run_id} marked as finished")

    def is_finished(self) -> bool:
        return self._finished


class RedisBrokerManager(BaseBrokerManager):
    """Manages RedisRunBroker instances with cross-instance cancel support.

    The local _brokers dict is a cache for status checks. Redis is the source
    of truth for event data. Cancel commands are broadcast via a dedicated
    pub/sub channel so any instance can cancel a run.
    """

    def __init__(self) -> None:
        self._brokers: dict[str, RedisRunBroker] = {}
        self._channel_prefix = settings.redis.REDIS_CHANNEL_PREFIX
        self._cache_prefix = f"{self._channel_prefix}cache:"
        self._counter_prefix = f"{self._channel_prefix}counter:"
        self._cancel_channel = f"{self._channel_prefix}cancel"
        self._listener_task: asyncio.Task[None] | None = None
        self._running: bool = False
        self._reseal_tasks: set[asyncio.Task[None]] = set()
        self._abandoned_checks: set[asyncio.Task[bool]] = set()

    def _make_broker(self, run_id: str) -> RedisRunBroker:
        """Create a RedisRunBroker for a run_id."""
        channel = f"{self._channel_prefix}{run_id}"
        cache_key = f"{self._cache_prefix}{run_id}"
        counter_key = f"{self._counter_prefix}{run_id}"
        return RedisRunBroker(run_id, channel, cache_key, counter_key)

    async def publish(
        self,
        run_id: str,
        payload: tuple[str, Any],
        *,
        attempt: RunAttempt | None,
        thread_id: str,
        user_id: str,
        resumable: bool = True,
    ) -> None:
        if attempt is None or attempt.run_id != run_id or attempt.lost or attempt.draining:
            return
        if payload[0] in {"end", "error"}:
            logger.warning("Ignoring reserved terminal event from graph", run_id=run_id)
            return

        async def verify() -> bool:
            pool = db_manager.lg_pool
            if pool is None:
                logger.warning("Cannot verify stream ownership without PostgreSQL", run_id=run_id)
                return False
            try:
                async with pool.connection() as conn:
                    cursor = await conn.execute(
                        "SELECT 1 FROM runs WHERE run_id=%s AND claimed_by=%s AND thread_id=%s "
                        "AND user_id=%s AND status='running'",
                        (run_id, attempt.claim_id, thread_id, user_id),
                    )
                    authorized = await cursor.fetchone()
            except (psycopg.Error, OSError, TimeoutError):
                logger.warning("Cannot verify stream ownership", run_id=run_id, exc_info=True)
                return False
            if authorized is None:
                attempt.lose_claim()
                return False
            return not attempt.lost and not attempt.draining

        async def authorize() -> bool:
            # Each abandoned check can hold a pool connection; keep most of the pool for checkpoints.
            if len(self._abandoned_checks) >= max(1, settings.pool.LANGGRAPH_MAX_POOL_SIZE // 4):
                logger.warning("Stalled ownership checks hold too many connections; dropping event", run_id=run_id)
                return False
            check = asyncio.create_task(verify())
            try:
                return await asyncio.shield(check)
            except asyncio.CancelledError:
                # After a cancel psycopg waits on the socket with no deadline; let that wait off the graph task.
                check.cancel()
                self._abandoned_checks.add(check)
                check.add_done_callback(self._release_check)
                raise

        await self.get_or_create_broker(run_id)._append(
            [payload], authorize=authorize, attempt=attempt, resumable=resumable
        )

    def _release_check(self, check: asyncio.Task[bool]) -> None:
        self._abandoned_checks.discard(check)
        if not check.cancelled() and (error := check.exception()) is not None:
            logger.warning("Abandoned ownership check failed", error_type=type(error).__name__)

    async def finish(self, run_id: str, status: str, *, error: dict[str, str] | None = None) -> None:
        broker = self.get_or_create_broker(run_id)
        events = [("end", {"status": status})]
        if error is not None:
            events.insert(0, ("error", error))
        sealed = await broker._append(events, authorize=None)
        broker.mark_finished()
        if not sealed:
            logger.warning("Stream seal unconfirmed; retrying in the background", run_id=run_id)
            task = asyncio.create_task(self._reseal(broker, events))
            self._reseal_tasks.add(task)
            task.add_done_callback(self._reseal_tasks.discard)

    @staticmethod
    async def _reseal(broker: RedisRunBroker, events: list[tuple[str, Any]]) -> None:
        loop = asyncio.get_running_loop()
        give_up_at = loop.time() + _RESEAL_WINDOW_SECONDS
        retry = 0
        while loop.time() < give_up_at:
            await asyncio.sleep(_backoff_delay(retry))
            retry += 1
            if await broker._write(events, authorize=None):
                logger.info("Stream sealed after retrying", run_id=broker.run_id, retries=retry)
                return
        logger.error("Stream left unsealed; readers on other instances may not see the end", run_id=broker.run_id)

    def get_or_create_broker(self, run_id: str) -> RedisRunBroker:
        if run_id not in self._brokers:
            self._brokers[run_id] = self._make_broker(run_id)
            logger.debug(f"Created Redis broker for run {run_id}")
        return self._brokers[run_id]

    def get_broker(self, run_id: str) -> RedisRunBroker | None:
        """Get an existing broker from the local cache, or None."""
        return self._brokers.get(run_id)

    def cleanup_broker(self, run_id: str) -> None:
        broker = self._brokers.pop(run_id, None)
        if broker:
            broker.mark_finished()
            logger.debug(f"Cleaned up Redis broker for run {run_id}")

    def remove_broker(self, run_id: str) -> None:
        broker = self._brokers.pop(run_id, None)
        if broker:
            broker.mark_finished()
            logger.debug(f"Removed Redis broker for run {run_id}")

    async def start(self) -> None:
        """Start the cancel command listener."""
        self._running = True
        self._listener_task = asyncio.create_task(self._listen_for_cancel_commands())
        logger.info("Redis broker manager started", cancel_channel=self._cancel_channel)

    async def stop(self) -> None:
        """Stop the cancel command listener and any seal retries."""
        self._running = False
        for task in list(self._reseal_tasks):
            task.cancel()
        await asyncio.gather(*self._reseal_tasks, return_exceptions=True)
        if self._listener_task and not self._listener_task.done():
            self._listener_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._listener_task
            self._listener_task = None
        logger.debug("Redis broker manager stopped")

    async def request_cancel(
        self,
        run_id: str,
        action: RunCancellationAction = "cancel",
        *,
        emit_end_event: bool = True,
    ) -> None:
        """Broadcast a cancel command via Redis pub/sub."""
        message = json.dumps(
            {
                "run_id": run_id,
                "action": action,
                # Older workers understand this flag during a rolling deployment.
                "emit_end_event": False,
            }
        )
        try:
            client = redis_manager.get_client()
            await client.publish(self._cancel_channel, message)
            logger.info(f"Published {action} command for run {run_id}")
        except RedisError as e:
            logger.error(f"Failed to publish {action} for run {run_id}: {e}")
            # Fall back to local execution - if the task is on this instance,
            # we can still cancel it even if Redis publish fails.
            await self._execute_cancel(run_id, emit_end_event=emit_end_event)

    async def get_event_sequence(self, run_id: str) -> int:
        """Read the current event sequence counter from Redis (O(1) GET)."""
        try:
            client = redis_manager.get_client()
            value = await client.get(f"{self._counter_prefix}{run_id}")
            if value is not None:
                return int(value)
        except (RedisError, ValueError) as e:
            logger.warning(f"Failed to read event counter for run {run_id}: {e}")
        return 0

    async def _listen_for_cancel_commands(self) -> None:
        """Background task: subscribe to cancel channel with reconnect backoff."""
        attempt = 0
        while self._running:
            try:
                await self._subscribe_and_handle_cancels()
                attempt = 0
            except asyncio.CancelledError:
                break
            except RedisError as e:
                attempt += 1
                delay = _backoff_delay(attempt)
                logger.error(
                    f"Cancel listener disconnected, retrying in {delay:.1f}s: {e}",
                    attempt=attempt,
                )
                await asyncio.sleep(delay)

    async def _subscribe_and_handle_cancels(self) -> None:
        """Subscribe to cancel channel and process commands until stopped."""
        client = redis_manager.get_client()
        pubsub = client.pubsub()
        await pubsub.subscribe(self._cancel_channel)

        try:
            while self._running:
                message = await pubsub.get_message(
                    ignore_subscribe_messages=True,
                    timeout=0.5,
                )
                if message is None:
                    continue
                if message["type"] != "message":
                    continue

                try:
                    data = json.loads(message["data"])
                    emit_end_event = data.get("emit_end_event", True)
                    if not isinstance(emit_end_event, bool):
                        raise ValueError("emit_end_event must be a boolean")
                    await self._execute_cancel(data["run_id"], emit_end_event=emit_end_event)
                except (json.JSONDecodeError, KeyError, ValueError) as e:
                    logger.warning(f"Invalid cancel message: {e}")
        finally:
            await pubsub.unsubscribe(self._cancel_channel)
            await pubsub.aclose()

    async def _execute_cancel(self, run_id: str, *, emit_end_event: bool = True) -> None:
        """Stop local attempts. Only the terminal database writer can publish an end event."""
        for task, attempt in active_attempts.items():
            if attempt.run_id == run_id and not task.done() and not attempt.cancelled and not attempt.completed:
                attempt.cancelled = True
                task.cancel()

    async def start_cleanup_task(self) -> None:
        """No-op. Redis TTL handles replay buffer expiry."""

    async def stop_cleanup_task(self) -> None:
        """No-op."""
