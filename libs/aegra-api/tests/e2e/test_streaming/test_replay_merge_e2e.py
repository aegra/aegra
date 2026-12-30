"""Runs the cluster replay merge script on a real Redis, which the unit and integration tests imitate.

The script touches a single key, so a standalone server runs it the same way a cluster shard does.
"""

import random
from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
import redis.asyncio as aioredis

from aegra_api.core.redis_manager import RedisManager
from aegra_api.services import redis_broker as redis_broker_module
from aegra_api.services.redis_broker import _REPLAY_MAX_EVENTS, _REPLAY_TTL_SECONDS, RedisRunBroker
from tests.fixtures.fake_redis_cluster import MERGE_CASES, merge_replay, replay_message

pytestmark = [pytest.mark.e2e, pytest.mark.prod_only, pytest.mark.asyncio]

type RedisClient = aioredis.Redis | aioredis.RedisCluster


@pytest.fixture
async def client(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[RedisClient]:
    manager = RedisManager()
    try:
        await manager.initialize()
        monkeypatch.setattr(redis_broker_module, "redis_manager", manager)
        yield manager.get_client()
    finally:
        await manager.close()


@pytest.fixture
async def broker(client: RedisClient) -> AsyncIterator[RedisRunBroker]:
    prefix = f"aegra-e2e:{uuid4()}:"
    broker = RedisRunBroker("run-1", f"{prefix}channel", f"{prefix}cache", f"{prefix}counter")
    yield broker
    # The replay list and counter can occupy different cluster slots.
    await client.delete(broker._cache_key)
    await client.delete(broker._counter_key)


@pytest.mark.parametrize(("stored", "missed", "expected"), MERGE_CASES.values(), ids=MERGE_CASES)
async def test_missed_events_are_merged_in_order(
    *, client: RedisClient, broker: RedisRunBroker, stored: list[str], missed: list[str], expected: list[str]
) -> None:
    if stored:
        await client.rpush(broker._cache_key, *stored)

    await broker._save_batch(missed)

    assert await client.lrange(broker._cache_key, 0, -1) == expected
    assert 0 < await client.ttl(broker._cache_key) <= _REPLAY_TTL_SECONDS


async def test_stand_in_and_script_agree_on_random_buffers(client: RedisClient, broker: RedisRunBroker) -> None:
    """The unit and integration tests are only worth as much as this agreement."""
    rng = random.Random(853)
    for _ in range(300):
        events = [replay_message(number, rng.choice(["values"] * 9 + ["end"])) for number in range(1, 13)]
        stored = rng.sample(events, rng.randint(0, 8))
        missed = rng.sample(events, rng.randint(1, 6))
        await client.delete(broker._cache_key)
        if stored:
            await client.rpush(broker._cache_key, *stored)

        await broker._save_batch(missed)

        assert await client.lrange(broker._cache_key, 0, -1) == merge_replay(stored, missed), (stored, missed)


async def test_script_understands_the_events_the_broker_writes(client: RedisClient, broker: RedisRunBroker) -> None:
    for number in (1, 3):
        await broker.put(f"run-1_event_{number}", ("values", {"text": 'a "quoted" word', "number": number}))
    await broker.put("run-1_event_0", ("end", {"status": "success"}))

    await broker._save_batch([replay_message(2)])

    event_ids = [event_id for event_id, _ in await broker.replay(None)]
    assert event_ids == [f"run-1_event_{number}" for number in (1, 2, 3, 0)]


async def test_full_buffer_drops_its_oldest_events(client: RedisClient, broker: RedisRunBroker) -> None:
    await client.rpush(broker._cache_key, *(replay_message(number) for number in range(3, _REPLAY_MAX_EVENTS + 1)))

    await broker._save_batch([replay_message(number) for number in (1, 2, _REPLAY_MAX_EVENTS + 1)])

    expected = [replay_message(number) for number in range(2, _REPLAY_MAX_EVENTS + 2)]
    assert await client.lrange(broker._cache_key, 0, -1) == expected


async def test_counter_script_raises_and_allocates_with_expiry(client: RedisClient, broker: RedisRunBroker) -> None:
    key = broker._counter_key
    high_water = 1_800_000_000_000
    args = (redis_broker_module._CLUSTER_COUNTER_SCRIPT, 1, key)
    assert await client.execute_command("EVAL", *args, high_water, 0, _REPLAY_TTL_SECONDS) == high_water
    assert await client.execute_command("EVAL", *args, 0, 1, _REPLAY_TTL_SECONDS) == high_water + 2
    assert 0 < await client.ttl(key) <= _REPLAY_TTL_SECONDS
