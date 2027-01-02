"""Failover behavior of the Redis Cluster clients and broker, against real redis-py over real sockets."""

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.asyncio.cluster import RedisCluster
from redis.exceptions import TimeoutError as RedisTimeoutError

from aegra_api.core import redis_manager as redis_manager_module
from aegra_api.core.active_runs import active_runs
from aegra_api.core.redis_manager import REDIS_ERRORS, RedisManager
from aegra_api.services import redis_broker
from aegra_api.services import streaming_service as streaming_service_module
from aegra_api.services.event_streaming import session as session_module
from aegra_api.services.event_streaming.session import ThreadEventSession
from aegra_api.services.redis_broker import RedisBrokerManager, RedisRunBroker
from aegra_api.services.streaming_service import StreamingService
from aegra_api.utils import extract_event_sequence
from tests.fixtures.fake_redis_cluster import HOST, FakeNode, FakeRedisCluster

_SOCKET_TIMEOUT = 0.2
logger = logging.getLogger(__name__)
# Far above what a bounded client needs, far below the "forever" these tests guard against.
_DEADLINE = 15

ConnectManager = Callable[[list[FakeNode]], Awaitable[RedisManager]]


@pytest.fixture
async def cluster() -> AsyncIterator[FakeRedisCluster]:
    fake = FakeRedisCluster()
    fake.layout = [await fake.add_node(), await fake.add_node()]
    yield fake
    await fake.aclose()


@pytest.fixture
async def connect(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[ConnectManager]:
    """Initialize a RedisManager seeded with the given nodes and make the broker use it."""
    managers: list[RedisManager] = []
    settings = redis_manager_module.settings
    monkeypatch.setattr(settings.redis, "REDIS_CLUSTER_SOCKET_TIMEOUT", _SOCKET_TIMEOUT)
    monkeypatch.setattr(settings.worker, "BLOCKING_SOCKET_TIMEOUT_SECONDS", _SOCKET_TIMEOUT)
    monkeypatch.setattr(redis_broker, "_backoff_delay", lambda _attempt: 0.01)
    monkeypatch.setattr(redis_broker, "_SAVE_RETRY_SECONDS", 0.01)

    async def _connect(seeds: list[FakeNode]) -> RedisManager:
        hosts = ",".join(f"{HOST}:{node.port}" for node in seeds)
        monkeypatch.setattr(settings.redis, "REDIS_URL", f"redis+cluster://{hosts}")
        manager = RedisManager()
        await manager.initialize()
        managers.append(manager)
        monkeypatch.setattr(redis_broker, "redis_manager", manager)
        return manager

    yield _connect
    for manager in managers:
        await manager.close()


def _run_id_on_shards(cluster: FakeRedisCluster, *, down: list[str], up: str) -> tuple[str, FakeNode]:
    """A run whose keys under the ``down`` prefixes share a shard the ``up`` key is not on."""
    for index in range(1000):
        run_id = f"run-{index}"
        owners = [cluster.owner_of_key(f"{prefix}{run_id}") for prefix in down]
        if len(set(map(id, owners))) == 1 and cluster.owner_of_key(f"{up}{run_id}") is not owners[0]:
            return run_id, owners[0]
    raise AssertionError("no run id has the requested shard layout")


async def _collect(manager: RedisBrokerManager, run_id: str, received: list[tuple[str, Any]]) -> None:
    async for event in manager.get_or_create_broker(run_id).aiter():
        received.append(event)


async def _wait_for_subscriber(cluster: FakeRedisCluster, channel: str) -> None:
    async with asyncio.timeout(_DEADLINE):
        while not cluster.subscribers[channel]:
            await asyncio.sleep(0.01)


@contextlib.asynccontextmanager
async def _cancel_listener() -> AsyncIterator[str]:
    """Run a cancel listener, which sends no command of its own, and yield its channel."""
    manager = RedisBrokerManager()
    await manager.start()
    try:
        yield manager._cancel_channel
    finally:
        await manager.stop()


async def _emit(manager: RedisBrokerManager, run_id: str, payload: tuple[str, Any]) -> None:
    event_id = await manager.allocate_event_id(run_id)
    await manager.get_or_create_broker(run_id).put(event_id, payload)


async def test_command_reaches_promoted_node_when_the_old_one_stops_answering(
    cluster: FakeRedisCluster, connect: ConnectManager
) -> None:
    client = (await connect(cluster.layout)).get_client()
    # Opens the connection, so the freeze hits the command rather than the handshake.
    await client.rpush("queue", "run-1")
    dead, survivor = cluster.owner_of_key("queue"), await cluster.add_node()
    dead.frozen = True
    cluster.layout[cluster.layout.index(dead)] = survivor

    async with asyncio.timeout(_DEADLINE):
        await client.rpush("queue", "run-2")

    assert dead.calls["RPUSH"] >= 2, "the frozen node was never asked, so no timeout was exercised"
    assert cluster.lists["queue"] == ["run-1", "run-2"]


async def test_command_fails_within_a_bound_when_no_node_answers(
    cluster: FakeRedisCluster, connect: ConnectManager
) -> None:
    client = (await connect(cluster.layout)).get_client()
    for node in cluster.layout:
        node.frozen = True

    async with asyncio.timeout(_DEADLINE):
        with pytest.raises(REDIS_ERRORS):
            await client.rpush("queue", "run-1")


async def test_clients_recover_through_the_seed_after_every_node_is_replaced(
    cluster: FakeRedisCluster, connect: ConnectManager
) -> None:
    service = await cluster.add_node()
    manager = await connect([service])
    for client in (manager.get_client(), manager.get_blocking_client()):
        await client.rpush("queue", "before")
    retired = cluster.layout
    cluster.layout = [await cluster.add_node(), await cluster.add_node()]
    for node in retired:
        await node.stop()

    for client in (manager.get_client(), manager.get_blocking_client()):
        # The blocking client never retries, so its first command only triggers the refresh.
        for _ in range(3):
            try:
                await client.rpush("queue", "after")
                break
            except REDIS_ERRORS:
                continue
        else:
            pytest.fail("the client never found the new nodes")

    assert cluster.lists["queue"].count("after") == 2


async def test_healthy_shard_stays_reachable_when_two_other_primaries_fail(
    cluster: FakeRedisCluster, connect: ConnectManager
) -> None:
    cluster.layout.append(await cluster.add_node())
    client = (await connect(cluster.layout)).get_client()
    assert isinstance(client, RedisCluster)
    default, other, healthy = cluster.layout
    assert client.get_default_node().port == default.port
    keys = {
        node.port: next(key for index in range(1000) if cluster.owner_of_key(key := f"key-{index}") is node)
        for node in (other, healthy)
    }
    await client.incr(keys[healthy.port])

    await default.stop()
    await other.stop()
    with pytest.raises(REDIS_ERRORS):
        await client.get(keys[other.port])

    async with asyncio.timeout(_DEADLINE):
        for attempt in range(len(cluster.layout)):
            try:
                value = await client.get(keys[healthy.port])
            except REDIS_ERRORS as exc:
                logger.debug("Retrying healthy shard lookup after %s", exc)
                if attempt == len(cluster.layout) - 1:
                    raise
            else:
                assert value == "1"
                break


async def test_timed_out_blpop_is_sent_once(cluster: FakeRedisCluster, connect: ConnectManager) -> None:
    client = (await connect(cluster.layout)).get_blocking_client()
    # Opens the connection, so the freeze hits the BLPOP rather than the handshake.
    assert await client.blpop("queue", timeout=1) is None
    for node in cluster.layout:
        node.frozen = True
        node.calls.clear()

    async with asyncio.timeout(_DEADLINE):
        with pytest.raises(RedisTimeoutError):
            await client.blpop("queue", timeout=1)

    assert sum(node.calls["BLPOP"] for node in cluster.layout) == 1


async def test_ask_to_a_node_without_slots_is_followed(cluster: FakeRedisCluster, connect: ConnectManager) -> None:
    manager = await connect(cluster.layout)
    cluster.migrating_to = await cluster.add_node()

    await manager.get_client().rpush("queue", "run-1")
    popped = await manager.get_blocking_client().blpop("queue", timeout=1)

    assert popped is not None
    assert list(popped) == ["queue", "run-1"]
    assert cluster.migrating_to.calls["RPUSH"] == 1
    assert cluster.migrating_to.calls["BLPOP"] == 1


@pytest.mark.parametrize("known_target", [False, True])
async def test_concurrent_ask_redirects_keep_the_allowance_on_the_command_connection(
    cluster: FakeRedisCluster, connect: ConnectManager, known_target: bool
) -> None:
    manager = await connect(cluster.layout)
    client = manager.get_client()
    assert isinstance(client, RedisCluster)
    target = cluster.layout[1] if known_target else await cluster.add_node()
    key = next(f"ask-{i}" for i in range(100) if cluster.owner_of_key(f"ask-{i}") is cluster.layout[0])
    cluster.migrating_to = target

    await client.rpush(key, "first")
    node = client.get_node(host=HOST, port=target.port)
    assert node is not None
    await asyncio.gather(*(client.execute_command("PING", target_nodes=node) for _ in range(2)))
    assert len(node._free) >= 2

    async with asyncio.timeout(_DEADLINE):
        counts = await asyncio.gather(client.rpush(key, "second"), client.rpush(key, "third"))
        last = await client.rpush(key, "fourth")

    assert sorted(counts) == [2, 3]
    assert last == 4
    assert target.calls["ASKING"] == 4


async def test_subscriber_leaves_a_dead_default_node(cluster: FakeRedisCluster, connect: ConnectManager) -> None:
    client = (await connect(cluster.layout)).get_client()
    dead = cluster.layout[0]
    client.set_default_node(client.get_node(host=HOST, port=dead.port))
    await dead.stop()
    consumer = RedisBrokerManager()
    channel = f"{consumer._channel_prefix}run-1"
    received: list[tuple[str, Any]] = []

    task = asyncio.create_task(_collect(consumer, "run-1", received))
    await _wait_for_subscriber(cluster, channel)
    cluster.publish(channel, '{"event_id": "run-1_event_1", "payload": ["end", {"status": "success"}]}')
    await asyncio.wait_for(task, _DEADLINE)

    assert received == [("run-1_event_1", ("end", {"status": "success"}))]


async def test_live_events_keep_flowing_and_increasing_while_the_counter_shard_is_down(
    cluster: FakeRedisCluster, connect: ConnectManager
) -> None:
    await connect(cluster.layout)
    producer, consumer = RedisBrokerManager(), RedisBrokerManager()
    run_id, counter_node = _run_id_on_shards(
        cluster, down=[producer._counter_prefix, producer._channel_prefix], up=producer._cache_prefix
    )
    received: list[tuple[str, Any]] = []
    task = asyncio.create_task(_collect(consumer, run_id, received))
    await _wait_for_subscriber(cluster, f"{consumer._channel_prefix}{run_id}")

    await _emit(producer, run_id, ("values", {"step": "before"}))
    await counter_node.stop()
    await _wait_for_subscriber(cluster, f"{consumer._channel_prefix}{run_id}")
    await _emit(producer, run_id, ("values", {"step": "outage"}))
    await counter_node.start()
    await _emit(producer, run_id, ("values", {"step": "after"}))
    await _emit(producer, run_id, ("end", {"status": "success"}))
    await asyncio.wait_for(task, _DEADLINE)

    assert [payload[1].get("step") for _, payload in received] == ["before", "outage", "after", None]
    sequences = [extract_event_sequence(event_id) for event_id, _ in received]
    assert sequences == sorted(set(sequences)), "a consumer drops events whose sequence goes backwards"


async def test_live_event_is_published_while_the_replay_shard_is_down(
    cluster: FakeRedisCluster, connect: ConnectManager
) -> None:
    await connect(cluster.layout)
    producer, consumer = RedisBrokerManager(), RedisBrokerManager()
    run_id, replay_node = _run_id_on_shards(
        cluster, down=[producer._cache_prefix, producer._channel_prefix], up=producer._counter_prefix
    )
    await replay_node.stop()
    received: list[tuple[str, Any]] = []
    task = asyncio.create_task(_collect(consumer, run_id, received))
    await _wait_for_subscriber(cluster, f"{consumer._channel_prefix}{run_id}")

    await _emit(producer, run_id, ("end", {"status": "success"}))
    await asyncio.wait_for(task, _DEADLINE)

    assert [payload for _, payload in received] == [("end", {"status": "success"})]


async def test_idle_subscriber_finds_the_new_nodes_after_every_node_is_replaced(
    cluster: FakeRedisCluster, connect: ConnectManager
) -> None:
    await connect([await cluster.add_node()])
    async with _cancel_listener() as channel:
        await _wait_for_subscriber(cluster, channel)
        retired = cluster.layout
        cluster.layout = [await cluster.add_node(), await cluster.add_node()]
        for node in retired:
            await node.stop()

        await _wait_for_subscriber(cluster, channel)

        assert cluster.node_serving(channel) in cluster.layout


async def test_subscriber_leaves_a_node_that_stays_connected_but_stops_answering(
    cluster: FakeRedisCluster, connect: ConnectManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_HEALTH_CHECK_INTERVAL", 1)
    await connect(cluster.layout)
    async with _cancel_listener() as channel:
        await _wait_for_subscriber(cluster, channel)
        silent = cluster.node_serving(channel)
        silent.frozen = True
        cluster.layout = [await cluster.add_node() if node is silent else node for node in cluster.layout]
        cluster.subscribers[channel].clear()

        await _wait_for_subscriber(cluster, channel)

        assert cluster.node_serving(channel) is not silent


async def test_idle_subscriber_keeps_its_connection_while_the_node_answers(
    cluster: FakeRedisCluster, connect: ConnectManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_HEALTH_CHECK_INTERVAL", 1)
    await connect(cluster.layout)
    async with _cancel_listener() as channel:
        await _wait_for_subscriber(cluster, channel)
        before = set(cluster.subscribers[channel])
        node = cluster.node_serving(channel)
        node.calls.clear()

        async with asyncio.timeout(_DEADLINE):
            while node.calls["PING"] < 2:
                await asyncio.sleep(0.05)
        # Longer than the time a silent node is given.
        await asyncio.sleep(_SOCKET_TIMEOUT * 4)

        assert cluster.subscribers[channel] == before


async def test_sequence_keeps_increasing_when_another_worker_takes_over_after_an_outage(
    cluster: FakeRedisCluster, connect: ConnectManager
) -> None:
    await connect(cluster.layout)
    first_worker, second_worker = RedisBrokerManager(), RedisBrokerManager()
    run_id, counter_node = _run_id_on_shards(
        cluster, down=[first_worker._counter_prefix], up=first_worker._cache_prefix
    )
    await _emit(first_worker, run_id, ("values", {"step": "before"}))
    await counter_node.stop()
    await _emit(first_worker, run_id, ("values", {"step": "outage"}))
    await counter_node.start()

    await _emit(second_worker, run_id, ("values", {"step": "taken over"}))

    events = await second_worker.get_or_create_broker(run_id).replay(None)
    sequences = [extract_event_sequence(event_id) for event_id, _ in events]
    assert len(sequences) == 3
    assert sequences == sorted(set(sequences)), "a consumer drops events whose sequence goes backwards"


async def test_close_leaves_no_connection_open_after_a_timed_out_command(
    cluster: FakeRedisCluster, connect: ConnectManager
) -> None:
    manager = await connect([await cluster.add_node()])
    for client in (manager.get_client(), manager.get_blocking_client()):
        await client.rpush("queue", "run-1")
        cluster.owner_of_key("queue").frozen = True
        with pytest.raises(REDIS_ERRORS):
            await client.blpop("queue", timeout=1)
        cluster.owner_of_key("queue").frozen = False

    await manager.close()

    async with asyncio.timeout(_DEADLINE):
        while cluster.open_connections():
            await asyncio.sleep(0.01)


def _custom(value: str) -> tuple[str, dict[str, Any]]:
    return ("custom", {"params": {"data": value, "namespace": []}})


async def _wait_until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(_DEADLINE):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("ends_during_outage", [True, False])
async def test_events_missed_by_the_replay_shard_are_stored_in_order_once_it_is_back(
    cluster: FakeRedisCluster, connect: ConnectManager, ends_during_outage: bool
) -> None:
    await connect(cluster.layout)
    manager = RedisBrokerManager()
    run_id, node = _run_id_on_shards(cluster, down=[manager._cache_prefix], up=manager._counter_prefix)
    await _emit(manager, run_id, ("values", 0))
    await node.stop()
    await _emit(manager, run_id, ("values", 1))
    await _emit(manager, run_id, ("values", 2))

    if ends_during_outage:
        await _emit(manager, run_id, ("end", {"status": "success"}))
        manager.cleanup_broker(run_id)
        await node.start()
    else:
        await node.start()
        await _emit(manager, run_id, ("end", {"status": "success"}))

    await _wait_until(lambda: len(cluster.lists[f"{manager._cache_prefix}{run_id}"]) >= 4)
    replayed = await RedisBrokerManager().get_or_create_broker(run_id).replay(None)
    assert [payload for _, payload in replayed] == [
        ("values", 0),
        ("values", 1),
        ("values", 2),
        ("end", {"status": "success"}),
    ]


async def test_replay_shard_recovers_independently_of_the_counter(
    cluster: FakeRedisCluster, connect: ConnectManager
) -> None:
    await connect(cluster.layout)
    manager = RedisBrokerManager()
    run_id, replay_node = _run_id_on_shards(cluster, down=[manager._cache_prefix], up=manager._counter_prefix)
    counter_node = cluster.owner_of_key(f"{manager._counter_prefix}{run_id}")
    try:
        await replay_node.stop()
        await _emit(manager, run_id, ("end", {"status": "success"}))
        await counter_node.stop()
        await replay_node.start()

        await _wait_until(lambda: bool(cluster.lists[f"{manager._cache_prefix}{run_id}"]))
        replay = await manager.get_or_create_broker(run_id).replay(None)
        assert [payload for _, payload in replay] == [("end", {"status": "success"})]
    finally:
        await manager.stop()


async def test_replay_keeps_its_order_when_another_worker_takes_over_before_the_save(
    cluster: FakeRedisCluster, connect: ConnectManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    await connect(cluster.layout)
    first_worker, second_worker = RedisBrokerManager(), RedisBrokerManager()
    run_finished = asyncio.Event()
    save = RedisRunBroker._save_batch

    async def _save_once_the_run_finished(broker: RedisRunBroker, batch: list[str]) -> None:
        await run_finished.wait()
        await save(broker, batch)

    monkeypatch.setattr(RedisRunBroker, "_save_batch", _save_once_the_run_finished)
    run_id, node = _run_id_on_shards(cluster, down=[first_worker._cache_prefix], up=first_worker._counter_prefix)
    await _emit(first_worker, run_id, ("values", 0))
    await node.stop()
    await _emit(first_worker, run_id, ("values", 1))
    await node.start()

    await _emit(second_worker, run_id, ("values", 2))
    await _emit(second_worker, run_id, ("end", {"status": "success"}))
    run_finished.set()
    await _wait_until(lambda: not first_worker.get_or_create_broker(run_id)._unsaved)

    replayed = await RedisBrokerManager().get_or_create_broker(run_id).replay(None)
    assert [payload for _, payload in replayed] == [
        ("values", 0),
        ("values", 1),
        ("values", 2),
        ("end", {"status": "success"}),
    ]


async def test_sequence_keeps_increasing_when_the_replay_shard_is_down_during_a_takeover(
    cluster: FakeRedisCluster, connect: ConnectManager
) -> None:
    await connect(cluster.layout)
    first_worker, second_worker = RedisBrokerManager(), RedisBrokerManager()
    run_id, counter_node = _run_id_on_shards(
        cluster, down=[first_worker._counter_prefix], up=first_worker._cache_prefix
    )
    replay_node = cluster.owner_of_key(f"{first_worker._cache_prefix}{run_id}")
    await counter_node.stop()
    await _emit(first_worker, run_id, ("values", "fallback id"))
    await counter_node.start()

    await replay_node.stop()
    await _emit(second_worker, run_id, ("values", "taken over"))
    await replay_node.start()
    await _emit(second_worker, run_id, ("values", "recovered"))
    await _wait_until(lambda: not second_worker.get_or_create_broker(run_id)._unsaved)

    events = await RedisBrokerManager().get_or_create_broker(run_id).replay(None)
    assert [payload[1] for _, payload in events] == ["fallback id", "taken over", "recovered"]
    sequences = [extract_event_sequence(event_id) for event_id, _ in events]
    assert sequences == sorted(set(sequences)), "a consumer drops events whose sequence goes backwards"


async def test_takeover_sees_an_event_id_before_its_pending_replay_is_saved(
    cluster: FakeRedisCluster, connect: ConnectManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    await connect(cluster.layout)
    previous, successor = RedisBrokerManager(), RedisBrokerManager()
    replay_can_resume = asyncio.Event()
    reserve = AsyncMock(side_effect=lambda _run, _user, candidate: candidate)
    read = AsyncMock(side_effect=lambda _run, _user: reserve.call_args.args[-1] if reserve.called else 0)

    async def delay_save(_broker: RedisRunBroker, _batch: list[str]) -> None:
        await replay_can_resume.wait()

    monkeypatch.setattr(redis_broker, "reserve_event_sequence", reserve)
    monkeypatch.setattr(redis_broker, "read_event_sequence", read)
    monkeypatch.setattr(redis_broker, "record_event_sequence", AsyncMock())
    monkeypatch.setattr(RedisRunBroker, "_save_batch", delay_save)
    run_id, user_id = "run-1", "owner"
    nodes = list(cluster.layout)
    try:
        for node in nodes:
            await node.stop()
        await previous.start_run_sequence(run_id, user_id)
        fallback = await previous.allocate_event_id(run_id)
        await previous.get_or_create_broker(run_id).put(fallback, ("values", {"step": "first"}))
        for node in nodes:
            await node.start()

        assert not await successor.get_or_create_broker(run_id).replay(None)
        # A broker can be reused by a returning worker that still has an older local floor.
        successor._last_sequences[run_id] = 1
        await successor.start_run_sequence(run_id, user_id)
        recovered = await successor.allocate_event_id(run_id)
        assert extract_event_sequence(recovered) > extract_event_sequence(fallback)
        reserve.assert_awaited_once()
        read.assert_awaited_with(run_id, user_id)
    finally:
        await previous.stop()


async def test_takeover_skips_successful_ids_published_before_replay_recovers(
    cluster: FakeRedisCluster, connect: ConnectManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = (await connect(cluster.layout)).get_client()
    previous, successor = RedisBrokerManager(), RedisBrokerManager()
    run_id, counter = _run_id_on_shards(
        cluster, down=[previous._counter_prefix, previous._channel_prefix], up=previous._cache_prefix
    )
    cache = cluster.owner_of_key(f"{previous._cache_prefix}{run_id}")
    watermark = 0

    async def reserve(_run_id: str, _user_id: str, minimum: int) -> int:
        nonlocal watermark
        watermark = max(watermark + 1, minimum)
        return watermark

    async def record(_run_id: str, _user_id: str, sequence: int) -> None:
        nonlocal watermark
        watermark = max(watermark, sequence)

    async def pause_replay(_broker: RedisRunBroker, _batch: list[str]) -> None:
        await asyncio.Future()

    reserve_id = AsyncMock(side_effect=reserve)
    monkeypatch.setattr(redis_broker, "read_event_sequence", AsyncMock(side_effect=lambda *_: watermark))
    monkeypatch.setattr(redis_broker, "reserve_event_sequence", reserve_id)
    monkeypatch.setattr(redis_broker, "record_event_sequence", record)
    monkeypatch.setattr(RedisRunBroker, "_save_batch", pause_replay)
    await previous.start_run_sequence(run_id, "owner")
    try:
        await cache.stop()
        await counter.stop()
        fallback = await previous.allocate_event_id(run_id)
        await previous.get_or_create_broker(run_id).put(fallback, ("values", 1))

        await counter.start()
        async with asyncio.timeout(_DEADLINE):
            while True:
                try:
                    await client.get(f"{previous._counter_prefix}{run_id}")
                except REDIS_ERRORS:
                    await asyncio.sleep(0.01)
                else:
                    break
        redis_id = await previous.allocate_event_id(run_id)
        await previous.get_or_create_broker(run_id).put(redis_id, ("values", 2))
        reserve_id.assert_awaited_once()
        assert counter.calls["PUBLISH"] == 1

        await cache.start()
        await counter.stop()
        await successor.start_run_sequence(run_id, "owner")
        assert not await successor.get_or_create_broker(run_id).replay(None)
        successor_id = await successor.allocate_event_id(run_id)

        assert extract_event_sequence(successor_id) > extract_event_sequence(redis_id)
    finally:
        await previous.stop()


async def test_late_client_gets_live_events_after_a_worker_that_was_cut_off_saves_its_own(
    cluster: FakeRedisCluster, connect: ConnectManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker numbered its events by time while it could not reach the counter. A client that
    replays such an id skips every live event with a lower one.
    """
    await connect(cluster.layout)
    cut_off, successor, api = RedisBrokerManager(), RedisBrokerManager(), RedisBrokerManager()
    monkeypatch.setattr(streaming_service_module, "broker_manager", api)
    reconnected = asyncio.Event()
    save = RedisRunBroker._save_batch

    async def _save_once_reconnected(broker: RedisRunBroker, batch: list[str]) -> None:
        await reconnected.wait()
        await save(broker, batch)

    monkeypatch.setattr(RedisRunBroker, "_save_batch", _save_once_reconnected)
    nodes = list(cluster.layout)
    for node in nodes:
        await node.stop()
    await _emit(cut_off, "run-1", ("values", {"step": "cut off"}))
    for node in nodes:
        await node.start()
    await _emit(successor, "run-1", ("values", {"step": "taken over"}))
    reconnected.set()
    await _wait_until(lambda: not cut_off.get_or_create_broker("run-1")._unsaved)

    async def _read_stream() -> str:
        run = MagicMock(run_id="run-1", status="running")
        return "".join([chunk async for chunk in StreamingService().stream_run_execution(run)])

    client = asyncio.create_task(_read_stream())
    await _wait_for_subscriber(cluster, f"{api._channel_prefix}run-1")
    await _emit(successor, "run-1", ("values", {"step": "live"}))
    await _emit(successor, "run-1", ("end", {"status": "success"}))
    async with asyncio.timeout(_DEADLINE):
        received = await client

    assert [step for step in ("cut off", "taken over", "live") if step not in received] == []
    assert "event: end" in received


async def test_v2_cursor_issued_during_an_outage_does_not_hide_a_later_run(
    cluster: FakeRedisCluster, connect: ConnectManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A v2 cursor counts events, so one the replay buffer never stored shifts every later position."""
    await connect(cluster.layout)
    manager = RedisBrokerManager()
    run_id, node = _run_id_on_shards(cluster, down=[manager._cache_prefix], up=manager._counter_prefix)
    channel = f"{manager._channel_prefix}{run_id}"
    runs: list[tuple[str, str | None, str | None]] = [(run_id, "running", "agent")]

    async def _list_runs() -> list[tuple[str, str | None, str | None]]:
        return list(runs)

    async def _read_stream(since: int | None) -> list[dict[str, Any]]:
        # Each connection may land on another instance, so it never shares the producer's brokers.
        monkeypatch.setattr(session_module, "broker_manager", RedisBrokerManager())
        session = ThreadEventSession(
            "thread", channels={"custom"}, list_run_ids=_list_runs, since=since, idle_grace_seconds=0.5
        )
        return [envelope async for envelope in session.stream()]

    live = asyncio.create_task(_read_stream(None))
    await _wait_for_subscriber(cluster, channel)
    await node.stop()
    await _wait_for_subscriber(cluster, channel)
    for value in ("a", "b", "c"):
        await _emit(manager, run_id, _custom(value))
    await node.start()
    await _emit(manager, run_id, ("end", {"status": "success"}))
    runs[0] = (run_id, "success", "agent")
    async with asyncio.timeout(_DEADLINE):
        received = await live
    assert len(received) == 3, "the live client must have been handed a cursor past the unsaved events"
    await _wait_until(lambda: not manager.get_or_create_broker(run_id)._unsaved)

    runs.append(("later-run", "success", "agent"))
    await _emit(manager, "later-run", _custom("new"))
    await _emit(manager, "later-run", ("end", {"status": "success"}))
    async with asyncio.timeout(_DEADLINE):
        resumed = await _read_stream(received[-1]["seq"])

    assert [envelope["params"]["data"] for envelope in resumed] == [{"payload": "new"}]


async def test_replay_write_that_loses_its_reply_keeps_its_expiry_and_is_stored_once(
    cluster: FakeRedisCluster, connect: ConnectManager
) -> None:
    await connect(cluster.layout)
    manager = RedisBrokerManager()
    run_id, node = _run_id_on_shards(cluster, down=[manager._cache_prefix], up=manager._counter_prefix)
    cache_key = f"{manager._cache_prefix}{run_id}"
    for value in (0, 1):
        node.dies_after_replay_write = True
        await _emit(manager, run_id, ("values", value))
        await _wait_until(lambda: not node.dies_after_replay_write)
        assert cache_key in cluster.expiring, "the list would outlive its retention window"
        await node.start()
    await _emit(manager, run_id, ("values", 2))
    await _wait_until(lambda: not manager.get_or_create_broker(run_id)._unsaved)

    replayed = await RedisBrokerManager().get_or_create_broker(run_id).replay(None)

    assert len(cluster.lists[cache_key]) == 3
    assert [payload for _, payload in replayed] == [("values", 0), ("values", 1), ("values", 2)]


async def test_cancel_listener_resubscribes_while_streams_hold_every_slot(
    cluster: FakeRedisCluster, connect: ConnectManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    await connect(cluster.layout)
    monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_MAX_CONNECTIONS", 1)
    async with _cancel_listener() as channel:
        await _wait_for_subscriber(cluster, channel)
        stream = asyncio.create_task(_collect(RedisBrokerManager(), "stream", []))
        await _wait_for_subscriber(cluster, "aegra:run:stream")
        (lost,) = cluster.subscribers[channel]
        lost.transport.abort()
        cluster.unsubscribe(lost)

        await _wait_for_subscriber(cluster, channel)

        stream.cancel()
        await asyncio.gather(stream, return_exceptions=True)


async def test_own_run_is_cancelled_while_the_cancel_listener_is_away(
    cluster: FakeRedisCluster, connect: ConnectManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    await connect(cluster.layout)
    task = asyncio.create_task(asyncio.sleep(_DEADLINE))
    monkeypatch.setitem(active_runs, "own-run", task)

    await RedisBrokerManager().request_cancel("own-run")

    with pytest.raises(asyncio.CancelledError):
        await task
