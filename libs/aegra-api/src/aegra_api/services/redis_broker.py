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
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from itertools import islice
from typing import Any
from uuid import uuid4
from weakref import WeakValueDictionary

import redis.asyncio as aioredis
import structlog
from redis.asyncio.client import PubSub
from redis.asyncio.cluster import ClusterNode, RedisCluster
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy.exc import SQLAlchemyError

from aegra_api.core.active_runs import active_runs, explicit_run_cancellations
from aegra_api.core.redis_manager import REDIS_ERRORS, redis_manager
from aegra_api.core.serializers import GeneralSerializer
from aegra_api.models.enums import RunCancellationAction
from aegra_api.services.base_broker import REPLAY_RETENTION_SECONDS, BaseBrokerManager, BaseRunBroker
from aegra_api.services.run_event_sequence import read_event_sequence, record_event_sequence, reserve_event_sequence
from aegra_api.settings import settings
from aegra_api.utils import extract_event_sequence, generate_event_id

logger = structlog.getLogger(__name__)

_serializer = GeneralSerializer()

# Every write refreshes the TTL, so the buffer expires this long after the last
# event, matching the in-memory post-completion window.
_REPLAY_TTL_SECONDS = REPLAY_RETENTION_SECONDS
# Max events in the replay buffer (prevents unbounded growth)
_REPLAY_MAX_EVENTS = 10_000

# Append, trim and expire in one step, so a node lost midway cannot leave a buffer that never expires.
# Not MULTI: redis-py does not refresh the topology when a cluster transaction times out.
_CLUSTER_APPEND_SCRIPT = """
redis.call('RPUSH', KEYS[1], ARGV[3])
redis.call('LTRIM', KEYS[1], ARGV[1], -1)
redis.call('EXPIRE', KEYS[1], ARGV[2])
"""
# Put missed events at their place in the sequence, before the later ones another worker may have stored.
# One step on the server: a separate read would go stale each time that worker writes again.
_CLUSTER_MERGE_SCRIPT = """
-- Subscribers look for the end event in last place, whatever its sequence is.
local function order(raw)
  if string.find(raw, '^{"event_id": "[^"]*", "payload": %["end"') then return math.huge end
  return tonumber(string.match(raw, '^{"event_id": "[^"]*_event_(%d+)"')) or 0
end
local later, seen = {}, {}
for i = 3, #ARGV do
  local place = order(ARGV[i])
  local last = redis.call('LINDEX', KEYS[1], -1)
  while last and order(last) >= place do
    later[#later + 1] = redis.call('RPOP', KEYS[1])
    seen[last] = true
    last = redis.call('LINDEX', KEYS[1], -1)
  end
  -- Already there when an earlier attempt was applied but lost its reply.
  if not seen[ARGV[i]] then
    while #later > 0 and order(later[#later]) <= place do
      redis.call('RPUSH', KEYS[1], table.remove(later))
    end
    redis.call('RPUSH', KEYS[1], ARGV[i])
  end
end
while #later > 0 do redis.call('RPUSH', KEYS[1], table.remove(later)) end
redis.call('LTRIM', KEYS[1], ARGV[1], -1)
redis.call('EXPIRE', KEYS[1], ARGV[2])
"""
# Raise or increment a single counter and renew its TTL even if the reply is lost.
# Clock-scale allocations (>= 1e12) stay even so they never collide with odd fallback IDs.
_CLUSTER_COUNTER_SCRIPT = """
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
local inc = tonumber(ARGV[2])
local next = math.max(current, tonumber(ARGV[1])) + inc
if inc > 0 and next >= 1000000000000 and (next % 2) == 1 then
  next = next + 1
end
if next > current then
  redis.call('INCRBY', KEYS[1], string.format('%.0f', next - current))
end
redis.call('EXPIRE', KEYS[1], ARGV[3])
return next
"""
# Keeps one catch-up write after a long outage small enough for the socket timeout.
_CLUSTER_APPEND_BATCH = 100
# Pause between attempts to store the events a cluster shard missed.
_SAVE_RETRY_SECONDS = 2.0
# Bound how long an idle subscriber waits to discover a terminal event it missed.
_END_CHECK_INTERVAL = 5.0
# Bound how long a live terminal event waits for an in-flight replay recovery check.
_TERMINAL_REPLAY_WAIT_SECONDS = 0.25
# How far another worker's clock may run ahead before its time-based ids beat the ones issued here.
_CLOCK_SKEW_SECONDS = 60

# Reconnect backoff for Redis pub/sub listeners
_BACKOFF_BASE = 0.5
_BACKOFF_MAX = 30.0
_BACKOFF_FACTOR = 2.0

# Bounded retry for the write path (put). The read path (aiter) retries
# RedisError indefinitely; the write path must be bounded so a producer can't
# block forever, but it should still retry a transient blip rather than drop the
# event — a dropped event is a permanently lost SSE token.
_PUT_MAX_ATTEMPTS = 3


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


def _is_end_payload(payload: Any) -> bool:
    return isinstance(payload, tuple) and bool(payload) and payload[0] == "end"


def _merge_terminal_replay(
    recovered: list[tuple[str, Any]], delivered: set[str], pending_live: tuple[str, Any] | None
) -> list[tuple[str, Any]]:
    events = [(event_id, payload) for event_id, payload in recovered if event_id not in delivered]
    if pending_live is None or _is_end_payload(pending_live[1]):
        return events

    live_id = pending_live[0]
    if live_id in delivered or any(event_id == live_id for event_id, _ in events):
        return events
    # Non-resumable messages can be live even when the terminal replay has no copy.
    sequence = extract_event_sequence(live_id)
    index = next(
        (
            index
            for index, (event_id, payload) in enumerate(events)
            if _is_end_payload(payload) or (sequence > 0 and extract_event_sequence(event_id) > sequence)
        ),
        len(events),
    )
    events.insert(index, pending_live)
    return events


def _is_end_message(raw: str) -> bool:
    """Whether a buffered message is a run's final event."""
    return _is_end_payload(_deserialize_payload(json.loads(raw)["payload"]))


def _backoff_delay(attempt: int) -> float:
    """Calculate exponential backoff delay with jitter."""
    delay = min(_BACKOFF_BASE * (_BACKOFF_FACTOR**attempt), _BACKOFF_MAX)
    jitter = random.uniform(0, delay * 0.25)  # noqa: S311  # nosec B311
    return delay + jitter


_BROKER_ERRORS = REDIS_ERRORS


async def _publish(client: aioredis.Redis | RedisCluster, channel: str, message: str) -> None:
    """Publish on standalone/Sentinel clients and on RedisCluster, which has no publish() before redis-py 8."""
    if not isinstance(client, RedisCluster):
        await client.publish(channel, message)
        return
    try:
        # Routed by the channel's slot: one node per channel keeps a run's events in order.
        await client.execute_command("PUBLISH", channel, message)
    except _BROKER_ERRORS as e:
        logger.warning(f"Publish to {channel} failed on its own shard, trying another node: {e}")
        await client.execute_command("PUBLISH", channel, message, target_nodes=RedisCluster.RANDOM)


# Open SSE subscriptions on a cluster. They live outside the client's pools, so the cap is enforced here.
_cluster_pubsub_pools: set[aioredis.ConnectionPool] = set()


# Tasks storing events that a cluster shard missed. A run can end before its shard is back, so they
# outlive its broker and are only stopped with the manager.
_save_tasks: set[asyncio.Task[None]] = set()


class _ClusterPubSub(PubSub):
    """Raises once a health-check PING stays unanswered. redis-py sends it but never expects the reply,
    so a node that hangs without closing the connection would hold its subscribers forever.
    """

    _silent_since: float | None = None

    async def get_message(
        self, ignore_subscribe_messages: bool = False, timeout: float | None = 0.0
    ) -> dict[str, Any] | None:
        message = await super().get_message(ignore_subscribe_messages, timeout)
        now = asyncio.get_running_loop().time()
        # redis-py pushes next_health_check forward on every reply, so it only stays overdue on silence.
        conn = self.connection
        if conn is None or not conn.health_check_interval or now <= conn.next_health_check:
            self._silent_since = None
        elif self._silent_since is None:
            self._silent_since = now
        elif now - self._silent_since > settings.redis.REDIS_CLUSTER_SOCKET_TIMEOUT:
            raise RedisConnectionError("Cluster node stopped answering pub/sub health checks")
        return message


async def _pick_live_node(client: RedisCluster) -> ClusterNode:
    """Any node relays every channel, so a random one spreads subscribers and moves a reconnect elsewhere."""
    # Does nothing unless an earlier failure asked for a topology refresh.
    await client.initialize()
    if not client.get_nodes():
        raise RedisConnectionError("No cluster nodes available for pub/sub")
    node = client.get_random_node()
    # Pub/sub bypasses the cluster client, which only refreshes its topology after one of its own
    # commands fails. Without this probe a subscriber would keep picking nodes that are gone.
    await client.execute_command("PING", target_nodes=node)
    return node


def _cluster_pubsub_pool(node: ClusterNode, *, capped: bool = True) -> aioredis.ConnectionPool:
    """Build a single-connection pool. Nothing is awaited between the cap check and the registration,
    so concurrent subscribers cannot slip past the cap.
    """
    if capped and len(_cluster_pubsub_pools) >= settings.redis.REDIS_MAX_CONNECTIONS:
        raise RedisConnectionError("Too many pub/sub connections")
    pool_kwargs = dict(node.connection_kwargs)
    pool_kwargs.pop("host", None)
    pool_kwargs.pop("port", None)
    pool_kwargs.pop("event_dispatcher", None)
    pool_kwargs["decode_responses"] = True
    pool = aioredis.ConnectionPool(
        connection_class=node.connection_class,
        host=node.host,
        port=node.port,
        max_connections=1,
        **pool_kwargs,
    )
    if capped:
        _cluster_pubsub_pools.add(pool)
    return pool


@contextlib.asynccontextmanager
async def _subscribed(channel: str, *, capped: bool = True) -> AsyncIterator[PubSub]:
    """Subscribe to a channel, returning the pooled connection on every exit path."""
    client = redis_manager.get_client()
    owned_pool: aioredis.ConnectionPool | None = None
    pubsub: PubSub
    if isinstance(client, RedisCluster):
        owned_pool = _cluster_pubsub_pool(await _pick_live_node(client), capped=capped)
        pubsub = _ClusterPubSub(owned_pool)
    else:
        pubsub = client.pubsub()
    try:
        await pubsub.subscribe(channel)
        yield pubsub
    finally:
        if owned_pool is not None:
            _cluster_pubsub_pools.discard(owned_pool)
        # aclose() waits for the socket to close before it releases, so a cancel there loses the
        # pool slot. Closing with nowait first leaves it nothing to wait for.
        conn = getattr(pubsub, "connection", None)
        if conn is not None:
            await conn.disconnect(nowait=True)
        await pubsub.aclose()
        if owned_pool is not None:
            await owned_pool.disconnect()


class RedisRunBroker(BaseRunBroker):
    """Broker for a single run backed by Redis pub/sub + Redis Lists.

    Producer: RPUSH to list (replay buffer) + PUBLISH to channel (live).
    Consumer: LRANGE for replay, then SUBSCRIBE for live events.
    """

    def __init__(
        self,
        run_id: str,
        channel: str,
        cache_key: str,
        counter_key: str,
        *,
        record_unreplayed: Callable[[str, int], Awaitable[None]] | None = None,
    ) -> None:
        self.run_id = run_id
        self._channel = channel
        self._cache_key = cache_key
        self._counter_key = counter_key
        self._record_unreplayed = record_unreplayed
        self._finished = False
        # Cluster only: events already sent live that the replay buffer still lacks, oldest first.
        self._unsaved: deque[str] = deque(maxlen=_REPLAY_MAX_EVENTS)
        self._save_task: asyncio.Task[None] | None = None
        self._save_deadline = 0.0
        # Serializes writes for this run so concurrent put() calls (e.g. a
        # cancel/error signal racing a stream write) keep cache-then-publish
        # ordering — without it, a backoff sleep on one put could let a later
        # event's publish overtake an earlier one.
        self._write_lock = asyncio.Lock()

    async def put(self, event_id: str, payload: Any, *, resumable: bool = True) -> None:
        """Append an event to the replay buffer and publish it to live subscribers.

        Writes are retried with bounded backoff (see ``_write_with_retry``), so
        delivery is **at-least-once**: in the rare case a write times out *after*
        Redis already applied it, a retry may re-deliver the event. ``event_id``
        is stable (allocated once upstream), so consumers de-duplicate on
        ``Last-Event-ID`` during replay.
        """
        if self._finished:
            logger.warning(f"Attempted to put event {event_id} into finished broker for run {self.run_id}")
            return

        message = json.dumps(
            {
                "event_id": event_id,
                "payload": json.loads(_serialize_payload(payload)),
            }
        )

        is_end = _is_end_payload(payload)

        async with self._write_lock:
            # Cache and publish are retried independently so a publish failure
            # never re-runs the cache pipeline (which would double-write the
            # replay buffer and double-increment the sequence counter).
            # While earlier events wait to be saved, this one queues behind them and is sent live at once.
            cached = not resumable or (not self._unsaved and await self._try_write("cache", self._cache_event, message))
            # A cluster node relays the channel even while the shard holding the replay list is down.
            if cached or isinstance(redis_manager.get_client(), RedisCluster):
                if self._record_unreplayed is not None and (not cached or not resumable):
                    # The next owner must see this ID before any client can receive it live.
                    await self._record_unreplayed(self.run_id, extract_event_sequence(event_id))
                if not cached:
                    self._save_later(message)
                await self._try_write("publish", self._publish_event, message)

            # Even if Redis fails, mark finished for end events so aiter() can exit
            # rather than looping forever waiting for an end event that won't arrive.
            if is_end:
                self._finished = True

    async def _try_write(self, operation: str, op: Callable[[str], Awaitable[None]], message: str) -> bool:
        """Run a write with retries; log a final failure and report it as False."""
        try:
            await self._write_with_retry(op, message)
        except _BROKER_ERRORS as e:
            logger.error(
                f"Redis {operation} write failed for run {self.run_id} after {_PUT_MAX_ATTEMPTS} attempts: {e}"
            )
            return False
        return True

    async def _cache_event(self, message: str) -> None:
        """Append the event to the replay buffer and bump the sequence counter."""
        client = redis_manager.get_client()
        if isinstance(client, RedisCluster):
            # The counter may sit on another shard, whose outage must not fail this write.
            # allocate_event_id() already advances it for every event.
            await self._write_on_cluster(client, _CLUSTER_APPEND_SCRIPT, message)
            return
        pipe = client.pipeline()
        pipe.rpush(self._cache_key, message)
        pipe.ltrim(self._cache_key, -_REPLAY_MAX_EVENTS, -1)
        pipe.expire(self._cache_key, _REPLAY_TTL_SECONDS)
        pipe.incr(self._counter_key)
        pipe.expire(self._counter_key, _REPLAY_TTL_SECONDS)
        await pipe.execute()

    def _save_later(self, message: str) -> None:
        """Queue an event the replay buffer missed. A gap would shift the positions that v2 clients
        resume from, and hide later events from them.
        """
        self._unsaved.append(message)
        self._save_deadline = asyncio.get_running_loop().time() + _REPLAY_TTL_SECONDS
        if self._save_task is None or self._save_task.done():
            self._save_task = asyncio.create_task(self._save_missed_events())
            _save_tasks.add(self._save_task)
            self._save_task.add_done_callback(_save_tasks.discard)

    async def _save_missed_events(self) -> None:
        """Retry the queued events, oldest first, until they are stored or would have expired anyway."""
        logger.warning(f"Replay shard unavailable, saving events of run {self.run_id} in the background")
        while self._unsaved:
            if asyncio.get_running_loop().time() >= self._save_deadline:
                logger.error(f"Gave up saving {len(self._unsaved)} events of run {self.run_id}")
                self._unsaved.clear()
                return
            batch = list(islice(self._unsaved, _CLUSTER_APPEND_BATCH))
            try:
                await self._save_batch(batch)
            except _BROKER_ERRORS as e:
                logger.debug(f"Replay shard still unavailable for run {self.run_id}: {e}")
                await asyncio.sleep(_SAVE_RETRY_SECONDS)
                continue
            # Not a plain count: a full queue may have dropped some of these while they were being saved.
            saved = set(batch)
            while self._unsaved and self._unsaved[0] in saved:
                self._unsaved.popleft()
        logger.info(f"Saved the missed events of run {self.run_id}")

    async def _save_batch(self, batch: list[str]) -> None:
        client = redis_manager.get_client()
        sequence = max(extract_event_sequence(json.loads(raw)["event_id"]) for raw in batch)
        try:
            await client.execute_command(
                "EVAL", _CLUSTER_COUNTER_SCRIPT, 1, self._counter_key, sequence, 0, _REPLAY_TTL_SECONDS
            )
        except _BROKER_ERRORS as exc:
            # Replay and the counter can be on different shards. Save on the one we can reach.
            logger.debug("Could not raise the counter before replay recovery", run_id=self.run_id, error=str(exc))
        await self._write_on_cluster(client, _CLUSTER_MERGE_SCRIPT, *batch)

    async def _write_on_cluster(self, client: aioredis.Redis | RedisCluster, script: str, *messages: str) -> None:
        await client.execute_command(
            "EVAL", script, 1, self._cache_key, -_REPLAY_MAX_EVENTS, _REPLAY_TTL_SECONDS, *messages
        )

    async def _publish_event(self, message: str) -> None:
        """Broadcast the event to live subscribers."""
        client = redis_manager.get_client()
        await _publish(client, self._channel, message)

    async def _write_with_retry(self, op: Callable[[str], Awaitable[None]], message: str) -> None:
        """Run a Redis write with bounded exponential backoff.

        Mirrors the retry/backoff the read path (aiter) already applies, so a
        transient client-side blip (e.g. socket timeout) is retried instead of
        dropping the event. Bounded by ``_PUT_MAX_ATTEMPTS`` so a producer never
        blocks indefinitely; the final ``RedisError`` propagates to ``_try_write()``.
        """
        attempt = 0
        while True:
            try:
                await op(message)
                return
            except _BROKER_ERRORS as e:
                attempt += 1
                if attempt >= _PUT_MAX_ATTEMPTS:
                    raise
                delay = _backoff_delay(attempt)
                logger.warning(
                    f"Redis write failed for run {self.run_id}, retrying in {delay:.1f}s: {e}",
                    attempt=attempt,
                )
                await asyncio.sleep(delay)

    async def aiter(self) -> AsyncIterator[tuple[str, Any]]:
        attempt = 0
        delivered: deque[str] = deque(maxlen=_REPLAY_MAX_EVENTS)
        while not self._finished:
            try:
                async with contextlib.aclosing(self._subscribe_and_listen(delivered)) as events:
                    async for event_id, payload in events:
                        attempt = 0
                        yield event_id, payload
                # Clean exit from _subscribe_and_listen (end event or finished)
                break
            except _BROKER_ERRORS as e:
                attempt += 1
                delay = _backoff_delay(attempt)
                logger.warning(
                    f"Redis pub/sub error for run {self.run_id}, retrying in {delay:.1f}s: {e}",
                    attempt=attempt,
                )
                await asyncio.sleep(delay)

    async def _subscribe_and_listen(self, delivered: deque[str] | None = None) -> AsyncGenerator[tuple[str, Any]]:
        """Subscribe to the channel and yield events until end or disconnect."""
        if delivered is None:
            delivered = deque(maxlen=_REPLAY_MAX_EVENTS)
        async with _subscribed(self._channel) as pubsub:
            loop = asyncio.get_running_loop()
            next_end_check = loop.time()
            end_check: asyncio.Task[list[tuple[str, Any]]] | None = None
            try:
                while True:
                    if end_check is None and loop.time() >= next_end_check:
                        end_check = asyncio.create_task(self._recover_terminal_replay())

                    message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=0.5)
                    live: tuple[str, Any] | None = None
                    if message is not None and message["type"] == "message":
                        data = json.loads(message["data"])
                        event_id = data["event_id"]
                        # Redis can apply a publish and then lose its reply, causing a retry.
                        if not delivered or event_id != delivered[-1]:
                            live = event_id, _deserialize_payload(data["payload"])

                    events = [live] if live is not None else []
                    is_live_end = live is not None and _is_end_payload(live[1])
                    if is_live_end:
                        recovered = await self._reconcile_on_live_end(end_check)
                        end_check = None
                        next_end_check = loop.time() + _END_CHECK_INTERVAL
                        if recovered:
                            events = _merge_terminal_replay(recovered, set(delivered), live)
                    elif end_check is not None and end_check.done():
                        recovered = end_check.result()
                        end_check = None
                        next_end_check = loop.time() + _END_CHECK_INTERVAL
                        if recovered:
                            events = _merge_terminal_replay(recovered, set(delivered), live)
                    if not events and self._finished:
                        break

                    for event_id, payload in events:
                        delivered.append(event_id)
                        is_end = _is_end_payload(payload)
                        if is_end:
                            self._finished = True
                        yield event_id, payload
                        if is_end:
                            return
            finally:
                if end_check is not None:
                    end_check.cancel()
                    await asyncio.gather(end_check, return_exceptions=True)

    async def _reconcile_on_live_end(
        self, end_check: asyncio.Task[list[tuple[str, Any]]] | None
    ) -> list[tuple[str, Any]]:
        """Recover any buffered events before emitting a live terminal event."""
        deadline = asyncio.get_running_loop().time() + _TERMINAL_REPLAY_WAIT_SECONDS
        try:
            if self._save_task is not None and not self._save_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(self._save_task), _TERMINAL_REPLAY_WAIT_SECONDS)
                except TimeoutError:
                    logger.debug("Timed out waiting for background replay save before live end", run_id=self.run_id)
                    return end_check.result() if end_check is not None and end_check.done() else []

            if end_check is not None:
                recovered = (
                    end_check.result()
                    if end_check.done()
                    else await asyncio.wait_for(end_check, max(0.0, deadline - asyncio.get_running_loop().time()))
                )
                if recovered:
                    return recovered

            return await asyncio.wait_for(
                self._recover_terminal_replay(), max(0.0, deadline - asyncio.get_running_loop().time())
            )
        except TimeoutError:
            logger.debug("Timed out waiting for terminal replay recovery", run_id=self.run_id)
            return []
        finally:
            if end_check is not None and not end_check.done():
                end_check.cancel()
                await asyncio.gather(end_check, return_exceptions=True)

    async def _recover_terminal_replay(self) -> list[tuple[str, Any]]:
        if await self._check_end_in_buffer():
            replayed = await self.replay(None)
            if replayed and _is_end_payload(replayed[-1][1]):
                return replayed
        return []

    async def _check_end_in_buffer(self) -> bool:
        """Check if an 'end' event is already in the replay buffer.

        Poll while subscribed because the replay shard can recover after the live end was missed.
        """
        try:
            client = redis_manager.get_client()
            raw_messages = await client.lrange(self._cache_key, -1, -1)  # type: ignore[invalid-await]
            return bool(raw_messages and _is_end_message(raw_messages[0]))
        except _BROKER_ERRORS as e:
            logger.warning(f"Failed checking replay buffer for end event for run {self.run_id}: {e}")
        return False

    async def replay(self, last_event_id: str | None) -> list[tuple[str, Any]]:
        try:
            client = redis_manager.get_client()
            raw_messages = await client.lrange(self._cache_key, 0, _REPLAY_MAX_EVENTS - 1)  # type: ignore[invalid-await]
        except _BROKER_ERRORS as e:
            logger.error(f"Redis replay failed for run {self.run_id}: {e}")
            return []

        if not raw_messages:
            return []

        all_events: list[tuple[str, Any]] = []
        events_after: list[tuple[str, Any]] = []
        found_last = last_event_id is None
        seen: set[str] = set()
        for raw in raw_messages:
            data = json.loads(raw)
            event_id: str = data["event_id"]

            # Retries are at-least-once: a write that timed out after Redis applied it is sent again.
            # event_ids are unique per event, so a repeat is a duplicate.
            if event_id in seen:
                continue
            seen.add(event_id)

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
        # Highest sequence handed out per run, to keep ids increasing when the counter falls back.
        self._last_sequences: dict[str, int] = {}
        self._sequence_users: dict[str, str] = {}
        self._sequence_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._channel_prefix = settings.redis.REDIS_CHANNEL_PREFIX
        self._cache_prefix = f"{self._channel_prefix}cache:"
        self._counter_prefix = f"{self._channel_prefix}counter:"
        self._cancel_channel = f"{self._channel_prefix}cancel"
        # Marks our own cancel broadcasts, which request_cancel() has already applied here.
        self._instance_id = uuid4().hex
        self._listener_task: asyncio.Task[None] | None = None
        self._running: bool = False

    def _make_broker(self, run_id: str) -> RedisRunBroker:
        """Create a RedisRunBroker for a run_id."""
        channel = f"{self._channel_prefix}{run_id}"
        cache_key = f"{self._cache_prefix}{run_id}"
        counter_key = f"{self._counter_prefix}{run_id}"
        return RedisRunBroker(
            run_id, channel, cache_key, counter_key, record_unreplayed=self._record_unreplayed_sequence
        )

    async def _record_unreplayed_sequence(self, run_id: str, sequence: int) -> None:
        owner = self._sequence_users.get(run_id)
        if owner is None:
            return
        try:
            await record_event_sequence(run_id, owner, sequence)
        except (SQLAlchemyError, OSError) as exc:
            logger.warning("Could not persist an unreplayed event ID", run_id=run_id, error=str(exc))

    def get_or_create_broker(self, run_id: str) -> RedisRunBroker:
        if run_id not in self._brokers:
            self._brokers[run_id] = self._make_broker(run_id)
            logger.debug(f"Created Redis broker for run {run_id}")
        return self._brokers[run_id]

    def get_broker(self, run_id: str) -> RedisRunBroker | None:
        """Get an existing broker from the local cache, or None."""
        return self._brokers.get(run_id)

    def cleanup_broker(self, run_id: str) -> None:
        self._last_sequences.pop(run_id, None)
        self._sequence_users.pop(run_id, None)
        broker = self._brokers.pop(run_id, None)
        if broker:
            broker.mark_finished()
            logger.debug(f"Cleaned up Redis broker for run {run_id}")

    def remove_broker(self, run_id: str) -> None:
        self._last_sequences.pop(run_id, None)
        self._sequence_users.pop(run_id, None)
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
        """Stop the cancel command listener and the saving of missed events."""
        self._running = False
        if self._listener_task and not self._listener_task.done():
            self._listener_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._listener_task
            self._listener_task = None
        save_tasks = list(_save_tasks)
        if save_tasks:
            logger.warning(f"Stopping with unsaved replay events for {len(save_tasks)} runs")
        for task in save_tasks:
            task.cancel()
        await asyncio.gather(*save_tasks, return_exceptions=True)
        logger.debug("Redis broker manager stopped")

    async def request_cancel(
        self,
        run_id: str,
        action: RunCancellationAction = "cancel",
        *,
        emit_end_event: bool = True,
    ) -> None:
        """Cancel the run if it executes here, and tell the other instances via Redis pub/sub."""
        # Not left to our own listener: it may be reconnecting while the publish below succeeds.
        await self._execute_cancel(run_id, emit_end_event=emit_end_event)
        message = json.dumps(
            {
                "run_id": run_id,
                "action": action,
                "emit_end_event": emit_end_event,
                "origin": self._instance_id,
            }
        )
        try:
            client = redis_manager.get_client()
            await _publish(client, self._cancel_channel, message)
            logger.info(f"Published {action} command for run {run_id}")
        except _BROKER_ERRORS as e:
            logger.error(f"Failed to publish {action} for run {run_id}: {e}")

    async def get_event_sequence(self, run_id: str) -> int:
        """Read the current event sequence counter from Redis (O(1) GET)."""
        try:
            client = redis_manager.get_client()
            value = await client.get(f"{self._counter_prefix}{run_id}")
            if value is not None:
                return int(value)
        except (*_BROKER_ERRORS, ValueError) as e:
            logger.warning(f"Failed to read event counter for run {run_id}: {e}")
        return 0

    def _sequence_lock(self, run_id: str) -> asyncio.Lock:
        lock = self._sequence_locks.get(run_id)
        if lock is None:
            lock = asyncio.Lock()
            self._sequence_locks[run_id] = lock
        return lock

    async def start_run_sequence(self, run_id: str, user_id: str) -> None:
        if not isinstance(redis_manager.get_client(), RedisCluster):
            return
        async with self._sequence_lock(run_id):
            # An interrupted run can be claimed again by this same process.
            self._last_sequences.pop(run_id, None)
            self._sequence_users[run_id] = user_id

    async def allocate_event_id(self, run_id: str, *, user_id: str | None = None) -> str:
        """Serialize Redis allocation and fallback for a run in this process."""
        async with self._sequence_lock(run_id):
            durable: str | None = None
            if isinstance(redis_manager.get_client(), RedisCluster):
                if user_id is not None:
                    self._sequence_users[run_id] = user_id
                durable = self._sequence_users.get(run_id)
            last = await self._last_sequence(run_id, durable)
            try:
                seq = await self._next_sequence(run_id, last)
            except _BROKER_ERRORS as exc:
                logger.warning("Failed to allocate event ID in Redis", run_id=run_id, error=str(exc))
                seq = await self._fallback_sequence(run_id, last, durable)
            self._last_sequences[run_id] = seq
            return generate_event_id(run_id, seq)

    async def _fallback_sequence(self, run_id: str, last: int, owner: str | None) -> int:
        # Fallback IDs are odd so they stay disjoint from clock-scale Redis counter allocations (even).
        candidate = max(int(time.time() * 1000), last + 1) | 1
        if owner is not None:
            try:
                durable = await reserve_event_sequence(run_id, owner, candidate)
                if durable is not None:
                    return durable
            except (SQLAlchemyError, OSError) as exc:
                logger.warning("Could not persist fallback event ID", run_id=run_id, error=str(exc))
        return candidate

    async def _next_sequence(self, run_id: str, last: int) -> int:
        """INCR the shared counter. After a fallback id, or a failover that lost increments, lift it past
        the last id: consumers drop any event whose sequence goes backwards.
        """
        client = redis_manager.get_client()
        counter_key = f"{self._counter_prefix}{run_id}"
        if isinstance(client, RedisCluster):
            return int(
                await client.execute_command(
                    "EVAL", _CLUSTER_COUNTER_SCRIPT, 1, counter_key, last, 1, _REPLAY_TTL_SECONDS
                )
            )
        seq = int(await client.incr(counter_key))
        # A Redis call can yield while another local path raises the known floor.
        last = max(last, self._last_sequences.get(run_id, 0))
        if seq <= last:
            seq = int(await client.incrby(counter_key, last + 1 - seq))
        await client.expire(counter_key, _REPLAY_TTL_SECONDS)
        return seq

    async def _last_sequence(self, run_id: str, owner: str | None) -> int:
        """The id that the next one must pass."""
        known = self._last_sequences.get(run_id)
        if known is not None:
            return known
        durable = 0
        if owner is not None:
            try:
                durable = await read_event_sequence(run_id, owner)
            except (SQLAlchemyError, OSError) as exc:
                logger.warning("Could not read durable event ID", run_id=run_id, error=str(exc))
        try:
            return max(durable, await self._last_replayed_sequence(run_id))
        except _BROKER_ERRORS as exc:
            logger.warning("Could not read the last replay event", run_id=run_id, error=str(exc))
            # Redis can still hold healthy allocations above the durable fallback watermark.
            return max(durable, int((time.time() + _CLOCK_SKEW_SECONDS) * 1000))

    async def _last_replayed_sequence(self, run_id: str) -> int:
        """Sequence of the newest buffered event. A run taken over from another worker may end on a
        fallback id, which the shared counter never saw.
        """
        client = redis_manager.get_client()
        newest = await client.lrange(f"{self._cache_prefix}{run_id}", -1, -1)  # type: ignore[invalid-await]
        return extract_event_sequence(json.loads(newest[0])["event_id"]) if newest else 0

    async def _listen_for_cancel_commands(self) -> None:
        """Background task: subscribe to cancel channel with reconnect backoff."""
        attempt = 0
        while self._running:
            try:
                await self._subscribe_and_handle_cancels()
                attempt = 0
            except asyncio.CancelledError:
                break
            except _BROKER_ERRORS as e:
                attempt += 1
                delay = _backoff_delay(attempt)
                logger.error(
                    f"Cancel listener disconnected, retrying in {delay:.1f}s: {e}",
                    attempt=attempt,
                )
                await asyncio.sleep(delay)

    async def _subscribe_and_handle_cancels(self) -> None:
        """Subscribe to cancel channel and process commands until stopped."""
        # Uncapped: SSE streams filling every slot must not keep this instance from hearing cancels.
        async with _subscribed(self._cancel_channel, capped=False) as pubsub:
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
                    if data.get("origin") == self._instance_id:
                        continue
                    emit_end_event = data.get("emit_end_event", True)
                    if not isinstance(emit_end_event, bool):
                        raise ValueError("emit_end_event must be a boolean")
                    await self._execute_cancel(data["run_id"], emit_end_event=emit_end_event)
                except (json.JSONDecodeError, KeyError, ValueError) as e:
                    logger.warning(f"Invalid cancel message: {e}")

    async def _execute_cancel(self, run_id: str, *, emit_end_event: bool = True) -> None:
        """Cancel a locally-owned task and signal the broker."""
        task = active_runs.get(run_id)
        if task is None or task.done():
            return

        logger.info(f"Cancelling run {run_id} (local task found)")
        explicit_run_cancellations.add(run_id)
        task.cancel()

        broker = self.get_or_create_broker(run_id)
        if emit_end_event and not broker.is_finished():
            event_id = await self.allocate_event_id(run_id)
            await broker.put(event_id, ("end", {"status": "interrupted"}))
            # Do NOT call cleanup_broker here - execute_run's finally block
            # owns cleanup.  Leaving the finished broker in _brokers lets
            # signal_run_cancelled see is_finished() → True and skip the
            # duplicate end event.

    async def start_cleanup_task(self) -> None:
        """No-op. Redis TTL handles replay buffer expiry."""

    async def stop_cleanup_task(self) -> None:
        """No-op."""
