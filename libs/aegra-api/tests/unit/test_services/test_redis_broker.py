"""Unit tests for RedisRunBroker and RedisBrokerManager"""

import asyncio
import contextlib
import itertools
import json
import logging
import time
from collections import deque
from collections.abc import AsyncIterator, Sequence
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from redis.asyncio.client import PubSub
from redis.asyncio.cluster import ClusterNode, RedisCluster
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisClusterException

from aegra_api.services import redis_broker as redis_broker_module
from aegra_api.services.redis_broker import (
    _CLUSTER_COUNTER_SCRIPT,
    _CLUSTER_MERGE_SCRIPT,
    _PUT_MAX_ATTEMPTS,
    _REPLAY_MAX_EVENTS,
    _REPLAY_TTL_SECONDS,
    RedisBrokerManager,
    RedisRunBroker,
    _cluster_pubsub_pool,
    _deserialize_payload,
    _merge_terminal_replay,
    _pick_live_node,
    _publish,
    _serialize_payload,
    _subscribed,
)
from aegra_api.settings import settings
from aegra_api.utils import extract_event_sequence, generate_event_id
from tests.fixtures.fake_redis_cluster import MERGE_CASES, merge_replay, replay_message


class TestSerializationHelpers:
    """Test serialization/deserialization helpers"""

    def test_serialize_payload_simple_tuple(self) -> None:
        result = _serialize_payload(("values", {"key": "value"}))
        parsed = json.loads(result)
        assert parsed == ["values", {"key": "value"}]

    def test_serialize_payload_end_event(self) -> None:
        result = _serialize_payload(("end", {"status": "success"}))
        parsed = json.loads(result)
        assert parsed == ["end", {"status": "success"}]

    def test_serialize_payload_dict(self) -> None:
        result = _serialize_payload({"data": "test"})
        parsed = json.loads(result)
        assert parsed == {"data": "test"}

    def test_deserialize_payload_converts_list_to_tuple(self) -> None:
        result = _deserialize_payload(["values", {"key": "value"}])
        assert result == ("values", {"key": "value"})
        assert isinstance(result, tuple)

    def test_deserialize_payload_preserves_dict(self) -> None:
        result = _deserialize_payload({"data": "test"})
        assert result == {"data": "test"}

    def test_deserialize_payload_preserves_non_event_list(self) -> None:
        result = _deserialize_payload([1, 2, 3])
        assert result == [1, 2, 3]
        assert isinstance(result, list)

    def test_deserialize_payload_preserves_empty_list(self) -> None:
        result = _deserialize_payload([])
        assert result == []

    def test_deserialize_end_event(self) -> None:
        result = _deserialize_payload(["end", {"status": "success"}])
        assert result == ("end", {"status": "success"})
        assert isinstance(result, tuple)


class TestRedisRunBroker:
    """Test RedisRunBroker class"""

    def _make_broker(self, run_id: str = "run-123") -> RedisRunBroker:
        return RedisRunBroker(
            run_id,
            f"aegra:run:{run_id}",
            f"aegra:run:cache:{run_id}",
            f"aegra:run:counter:{run_id}",
        )

    @pytest.mark.asyncio
    async def test_put_publishes_and_caches(self) -> None:
        """Test that put() publishes to channel and stores in cache list via pipeline"""
        broker = self._make_broker()
        mock_pipe = MagicMock()
        mock_pipe.execute = AsyncMock()
        mock_client = MagicMock()
        mock_client.publish = AsyncMock()
        mock_client.pipeline.return_value = mock_pipe

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            await broker.put("evt-1", ("values", {"msg": "hello"}))

            # Should publish to channel
            mock_client.publish.assert_called_once()
            channel, message = mock_client.publish.call_args[0]
            assert channel == "aegra:run:run-123"

            data = json.loads(message)
            assert data["event_id"] == "evt-1"
            assert data["payload"] == ["values", {"msg": "hello"}]

            # Should use pipeline for cache operations
            mock_client.pipeline.assert_called_once()
            mock_pipe.rpush.assert_called_once()
            cache_key, cached_msg = mock_pipe.rpush.call_args[0]
            assert cache_key == "aegra:run:cache:run-123"
            assert json.loads(cached_msg) == data

            # Should trim, set TTL, and increment counter in pipeline
            mock_pipe.ltrim.assert_called_once()
            mock_pipe.expire.assert_called()
            mock_pipe.incr.assert_called_once_with("aegra:run:counter:run-123")
            mock_pipe.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_put_non_resumable_skips_cache(self) -> None:
        """Test that put() with resumable=False skips the cache pipeline"""
        broker = self._make_broker()
        mock_client = MagicMock()
        mock_client.publish = AsyncMock()

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            await broker.put("evt-1", ("values", {"msg": "hello"}), resumable=False)

            mock_client.publish.assert_called_once()
            mock_client.pipeline.assert_not_called()

    @pytest.mark.asyncio
    async def test_put_end_event_marks_finished(self) -> None:
        broker = self._make_broker()
        mock_pipe = MagicMock()
        mock_pipe.execute = AsyncMock()
        mock_client = MagicMock()
        mock_client.publish = AsyncMock()
        mock_client.pipeline.return_value = mock_pipe

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            await broker.put("evt-end", ("end", {"status": "success"}))

            assert broker.is_finished()

    @pytest.mark.asyncio
    async def test_put_after_finished_skips(self) -> None:
        broker = self._make_broker()
        broker.mark_finished()
        mock_client = MagicMock()
        mock_client.publish = AsyncMock()

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            await broker.put("evt-1", ("values", {"data": "test"}))

            mock_client.publish.assert_not_called()

    @pytest.mark.asyncio
    async def test_put_handles_redis_failure_gracefully(self) -> None:
        broker = self._make_broker()
        mock_pipe = MagicMock()
        mock_pipe.execute = AsyncMock(side_effect=RedisConnectionError("Redis down"))
        mock_client = MagicMock()
        mock_client.publish = AsyncMock()
        mock_client.pipeline.return_value = mock_pipe

        with (
            patch("aegra_api.services.redis_broker.redis_manager") as mock_rm,
            patch("aegra_api.services.redis_broker.asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_rm.get_client.return_value = mock_client

            # Should not raise even after retries are exhausted
            await broker.put("evt-1", ("values", {"data": "test"}))

        # Retried up to the bounded limit before giving up
        assert mock_pipe.execute.await_count == _PUT_MAX_ATTEMPTS

    @pytest.mark.asyncio
    async def test_put_retries_cache_write_then_succeeds(self) -> None:
        """A transient RedisError on the cache pipeline is retried, not dropped.

        Mirrors the read path (aiter), which already retries on RedisError.
        """
        broker = self._make_broker()
        mock_pipe = MagicMock()
        mock_pipe.execute = AsyncMock(side_effect=[RedisConnectionError("blip"), None])
        mock_client = MagicMock()
        mock_client.publish = AsyncMock()
        mock_client.pipeline.return_value = mock_pipe

        with (
            patch("aegra_api.services.redis_broker.redis_manager") as mock_rm,
            patch("aegra_api.services.redis_broker.asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
        ):
            mock_rm.get_client.return_value = mock_client

            await broker.put("evt-1", ("values", {"msg": "hi"}))

        assert mock_pipe.execute.await_count == 2  # one retry
        mock_client.publish.assert_awaited_once()  # publish runs after cache succeeds
        mock_sleep.assert_awaited()  # backed off between attempts

    @pytest.mark.asyncio
    async def test_put_retries_publish_without_rerunning_cache(self) -> None:
        """A publish failure retries publish only — the cache pipeline is not
        re-run, so the replay buffer is never double-written (no duplicate RPUSH)."""
        broker = self._make_broker()
        mock_pipe = MagicMock()
        mock_pipe.execute = AsyncMock()
        mock_client = MagicMock()
        mock_client.publish = AsyncMock(side_effect=[RedisConnectionError("blip"), None])
        mock_client.pipeline.return_value = mock_pipe

        with (
            patch("aegra_api.services.redis_broker.redis_manager") as mock_rm,
            patch("aegra_api.services.redis_broker.asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_rm.get_client.return_value = mock_client

            await broker.put("evt-1", ("values", {"msg": "hi"}))

        assert mock_client.publish.await_count == 2  # publish retried
        mock_pipe.execute.assert_awaited_once()  # cache written exactly once

    @pytest.mark.asyncio
    async def test_put_end_event_marks_finished_even_when_dropped(self) -> None:
        """If an 'end' event can't be delivered after retries, the broker is still
        marked finished so aiter() can exit instead of looping forever."""
        broker = self._make_broker()
        mock_pipe = MagicMock()
        mock_pipe.execute = AsyncMock(side_effect=RedisConnectionError("down"))
        mock_client = MagicMock()
        mock_client.publish = AsyncMock(side_effect=RedisConnectionError("down"))
        mock_client.pipeline.return_value = mock_pipe

        with (
            patch("aegra_api.services.redis_broker.redis_manager") as mock_rm,
            patch("aegra_api.services.redis_broker.asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_rm.get_client.return_value = mock_client

            await broker.put("evt-end", ("end", {"status": "success"}))

        assert broker.is_finished()

    @pytest.mark.asyncio
    async def test_put_serializes_concurrent_calls(self) -> None:
        """The per-broker write lock keeps concurrent put() calls from
        interleaving: a second put cannot start writing while the first is
        mid-flight, preserving cache-then-publish event ordering."""
        broker = self._make_broker()
        order: list[str] = []
        gate = asyncio.Event()

        async def slow_first_cache(message: str) -> None:
            order.append("A-cache-start")
            await gate.wait()  # hold the write lock until released
            order.append("A-cache-end")

        async def publish_noop(message: str) -> None:
            order.append("publish")

        async def second_cache(message: str) -> None:
            order.append("B-cache")

        broker._cache_event = slow_first_cache  # type: ignore[method-assign]
        broker._publish_event = publish_noop  # type: ignore[method-assign]
        task_a = asyncio.create_task(broker.put("evt-A", ("values", {})))
        await asyncio.sleep(0)  # let A acquire the lock and enter its cache write
        assert order == ["A-cache-start"]

        # B is queued while A holds the lock — it must not write yet.
        broker._cache_event = second_cache  # type: ignore[method-assign]
        task_b = asyncio.create_task(broker.put("evt-B", ("values", {})))
        await asyncio.sleep(0)
        assert "B-cache" not in order

        gate.set()  # release A
        await asyncio.gather(task_a, task_b)

        # A fully completes (cache then publish) before B begins.
        assert order == ["A-cache-start", "A-cache-end", "publish", "B-cache", "publish"]

    @pytest.mark.asyncio
    async def test_replay_dedups_adjacent_duplicate_event(self) -> None:
        """An at-least-once retry can RPUSH the same event twice; replay() drops
        the adjacent duplicate so a resuming client doesn't receive it twice."""
        broker = self._make_broker()
        mock_client = AsyncMock()
        mock_client.lrange.return_value = [
            json.dumps({"event_id": "evt-1", "payload": ["values", {"a": 1}]}),
            json.dumps({"event_id": "evt-2", "payload": ["values", {"a": 2}]}),
            json.dumps({"event_id": "evt-2", "payload": ["values", {"a": 2}]}),  # duplicate
            json.dumps({"event_id": "evt-3", "payload": ["end", {}]}),
        ]

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            events = await broker.replay(None)

        assert [event_id for event_id, _ in events] == ["evt-1", "evt-2", "evt-3"]

    @pytest.mark.asyncio
    async def test_aiter_dedups_adjacent_duplicate_live_event(self) -> None:
        """A republished (retried) live event with the same event_id is yielded once."""
        broker = self._make_broker()

        messages = [
            {"type": "message", "data": json.dumps({"event_id": "evt-1", "payload": ["values", {"msg": "hi"}]})},
            {"type": "message", "data": json.dumps({"event_id": "evt-1", "payload": ["values", {"msg": "hi"}]})},  # dup
            {"type": "message", "data": json.dumps({"event_id": "evt-2", "payload": ["end", {"status": "success"}]})},
        ]
        call_count = 0

        async def mock_get_message(ignore_subscribe_messages: bool = True, timeout: float = 0.5) -> dict | None:
            nonlocal call_count
            if call_count < len(messages):
                msg = messages[call_count]
                call_count += 1
                return msg
            return None

        mock_pubsub = AsyncMock()
        mock_pubsub.get_message = mock_get_message
        mock_pubsub.subscribe = AsyncMock()
        mock_pubsub.unsubscribe = AsyncMock()
        mock_pubsub.aclose = AsyncMock()

        mock_client = MagicMock()
        mock_client.pubsub.return_value = mock_pubsub
        mock_client.lrange = AsyncMock(return_value=[])

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            events: list[tuple[str, object]] = []
            async for event_id, payload in broker.aiter():
                events.append((event_id, payload))

        assert [event_id for event_id, _ in events] == ["evt-1", "evt-2"]

    @pytest.mark.asyncio
    async def test_aiter_yields_events(self) -> None:
        broker = self._make_broker()

        messages = [
            {"type": "message", "data": json.dumps({"event_id": "evt-1", "payload": ["values", {"msg": "hi"}]})},
            {"type": "message", "data": json.dumps({"event_id": "evt-2", "payload": ["end", {"status": "success"}]})},
        ]
        call_count = 0

        async def mock_get_message(ignore_subscribe_messages: bool = True, timeout: float = 0.5) -> dict | None:
            nonlocal call_count
            if call_count < len(messages):
                msg = messages[call_count]
                call_count += 1
                return msg
            return None

        mock_pubsub = AsyncMock()
        mock_pubsub.get_message = mock_get_message
        mock_pubsub.subscribe = AsyncMock()
        mock_pubsub.unsubscribe = AsyncMock()
        mock_pubsub.aclose = AsyncMock()

        mock_client = MagicMock()
        mock_client.pubsub.return_value = mock_pubsub
        # _check_end_in_buffer calls lrange — return empty (no end in buffer yet)
        mock_client.lrange = AsyncMock(return_value=[])

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            events: list[tuple[str, object]] = []
            async for event_id, payload in broker.aiter():
                events.append((event_id, payload))

        assert len(events) == 2
        assert events[0] == ("evt-1", ("values", {"msg": "hi"}))
        assert events[1] == ("evt-2", ("end", {"status": "success"}))

    @pytest.mark.asyncio
    async def test_aiter_skips_non_message_types(self) -> None:
        broker = self._make_broker()

        messages = [
            {"type": "subscribe", "data": None},
            {"type": "message", "data": json.dumps({"event_id": "evt-1", "payload": ["end", {}]})},
        ]
        call_count = 0

        async def mock_get_message(ignore_subscribe_messages: bool = True, timeout: float = 0.5) -> dict | None:
            nonlocal call_count
            if call_count < len(messages):
                msg = messages[call_count]
                call_count += 1
                return msg
            return None

        mock_pubsub = AsyncMock()
        mock_pubsub.get_message = mock_get_message
        mock_pubsub.subscribe = AsyncMock()
        mock_pubsub.unsubscribe = AsyncMock()
        mock_pubsub.aclose = AsyncMock()

        mock_client = MagicMock()
        mock_client.pubsub.return_value = mock_pubsub
        mock_client.lrange = AsyncMock(return_value=[])

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            events: list[tuple[str, object]] = []
            async for event_id, payload in broker.aiter():
                events.append((event_id, payload))

        assert len(events) == 1

    @pytest.mark.asyncio
    async def test_replay_returns_all_when_no_last_event_id(self) -> None:
        """Test replay returns all cached events when last_event_id is None"""
        broker = self._make_broker()
        mock_client = AsyncMock()
        mock_client.lrange.return_value = [
            json.dumps({"event_id": "evt-1", "payload": ["values", {"a": 1}]}),
            json.dumps({"event_id": "evt-2", "payload": ["values", {"a": 2}]}),
        ]

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            events = await broker.replay(None)

        assert len(events) == 2
        assert events[0] == ("evt-1", ("values", {"a": 1}))
        assert events[1] == ("evt-2", ("values", {"a": 2}))

    @pytest.mark.asyncio
    async def test_replay_returns_events_after_last_event_id(self) -> None:
        """Test replay returns only events after last_event_id"""
        broker = self._make_broker()
        mock_client = AsyncMock()
        mock_client.lrange.return_value = [
            json.dumps({"event_id": "evt-1", "payload": ["values", {"a": 1}]}),
            json.dumps({"event_id": "evt-2", "payload": ["values", {"a": 2}]}),
            json.dumps({"event_id": "evt-3", "payload": ["end", {}]}),
        ]

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            events = await broker.replay("evt-1")

        assert len(events) == 2
        assert events[0] == ("evt-2", ("values", {"a": 2}))
        assert events[1] == ("evt-3", ("end", {}))

    @pytest.mark.asyncio
    async def test_replay_returns_all_when_last_event_id_not_found(self) -> None:
        """Test replay returns all events when last_event_id is not in cache"""
        broker = self._make_broker()
        mock_client = AsyncMock()
        mock_client.lrange.return_value = [
            json.dumps({"event_id": "evt-1", "payload": ["values", {"a": 1}]}),
        ]

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            events = await broker.replay("evt-999")

        assert len(events) == 1
        assert events[0] == ("evt-1", ("values", {"a": 1}))

    @pytest.mark.asyncio
    async def test_replay_returns_empty_when_no_cache(self) -> None:
        broker = self._make_broker()
        mock_client = AsyncMock()
        mock_client.lrange.return_value = []

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            events = await broker.replay(None)

        assert events == []

    @pytest.mark.asyncio
    async def test_replay_handles_redis_failure(self) -> None:
        broker = self._make_broker()
        mock_client = AsyncMock()
        mock_client.lrange.side_effect = RedisConnectionError("Redis down")

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            events = await broker.replay(None)

        assert events == []

    @pytest.mark.asyncio
    async def test_check_end_in_buffer_returns_true_when_end_present(self) -> None:
        """Test that _check_end_in_buffer detects end events in replay buffer"""
        broker = self._make_broker()
        mock_client = AsyncMock()
        mock_client.lrange.return_value = [
            json.dumps({"event_id": "evt-end", "payload": ["end", {"status": "success"}]})
        ]

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client
            result = await broker._check_end_in_buffer()

        assert result is True

    @pytest.mark.asyncio
    async def test_check_end_in_buffer_returns_false_when_no_end(self) -> None:
        """Test that _check_end_in_buffer returns False when no end event"""
        broker = self._make_broker()
        mock_client = AsyncMock()
        mock_client.lrange.return_value = [json.dumps({"event_id": "evt-1", "payload": ["values", {"a": 1}]})]

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client
            result = await broker._check_end_in_buffer()

        assert result is False

    @pytest.mark.asyncio
    async def test_aiter_replays_end_already_in_buffer(self) -> None:
        """A run that ends between replay and subscribe still delivers its end."""
        broker = self._make_broker()

        async def poll(**_kwargs: Any) -> None:
            await asyncio.sleep(0)

        mock_pubsub = AsyncMock()
        mock_pubsub.subscribe = AsyncMock()
        mock_pubsub.unsubscribe = AsyncMock()
        mock_pubsub.aclose = AsyncMock()
        # Return None (no live messages) — should exit because end is in buffer
        mock_pubsub.get_message = AsyncMock(side_effect=poll)

        mock_client = MagicMock()
        mock_client.pubsub.return_value = mock_pubsub
        # _check_end_in_buffer sees end event in last position
        mock_client.lrange = AsyncMock(
            return_value=[json.dumps({"event_id": "evt-end", "payload": ["end", {"status": "success"}]})]
        )

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            events: list[tuple[str, object]] = []
            async for event_id, payload in broker.aiter():
                events.append((event_id, payload))

        assert events == [("evt-end", ("end", {"status": "success"}))]

    async def test_aiter_recovers_events_saved_after_subscribe(self, monkeypatch: pytest.MonkeyPatch) -> None:
        broker = self._make_broker()

        async def poll(**_kwargs: Any) -> None:
            await asyncio.sleep(0)

        missed = json.dumps({"event_id": "evt-1", "payload": ["values", {"value": 1}]})
        end = json.dumps({"event_id": "evt-2", "payload": ["end", {"status": "success"}]})
        mock_pubsub = AsyncMock(get_message=AsyncMock(side_effect=poll))
        mock_client = MagicMock(
            pubsub=MagicMock(return_value=mock_pubsub),
            lrange=AsyncMock(side_effect=[RedisConnectionError("replay unavailable"), [end], [missed, end]]),
        )
        monkeypatch.setattr("aegra_api.services.redis_broker._END_CHECK_INTERVAL", 0)
        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client
            events = [event async for event in broker.aiter()]

        assert events == [("evt-1", ("values", {"value": 1})), ("evt-2", ("end", {"status": "success"}))]

    async def test_live_delivery_continues_while_periodic_replay_check_stalls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        broker = self._make_broker()
        check_started = asyncio.Event()
        check_stopped = asyncio.Event()
        messages: asyncio.Queue[dict[str, str]] = asyncio.Queue()
        checks = 0

        async def check_tail(*_args: Any) -> list[str]:
            nonlocal checks
            checks += 1
            if checks == 1:
                return []
            check_started.set()
            try:
                await asyncio.Future()
            finally:
                check_stopped.set()
            return []

        async def poll(**_kwargs: Any) -> dict[str, str] | None:
            try:
                return await asyncio.wait_for(messages.get(), 0.01)
            except TimeoutError as exc:
                logging.getLogger(__name__).debug("Test poll timed out waiting for message: %s", exc)
                return None

        client = MagicMock(
            pubsub=MagicMock(return_value=AsyncMock(get_message=AsyncMock(side_effect=poll))),
            lrange=AsyncMock(side_effect=check_tail),
        )
        monkeypatch.setattr("aegra_api.services.redis_broker._END_CHECK_INTERVAL", 0)
        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = client
            stream = broker.aiter()
            try:
                async with asyncio.timeout(1):
                    read = asyncio.create_task(anext(stream))
                    await check_started.wait()
                    messages.put_nowait({"type": "message", "data": '{"event_id":"evt-1","payload":["values",1]}'})
                    first = await read
                    messages.put_nowait({"type": "message", "data": '{"event_id":"evt-2","payload":["end",{}]}'})
                    second = await anext(stream)
                    assert [first, second] == [("evt-1", ("values", 1)), ("evt-2", ("end", {}))]
            finally:
                await stream.aclose()

        assert check_stopped.is_set()

    @pytest.mark.parametrize("pending_kind", ["end", "cached", "live-only"])
    async def test_finished_replay_merges_pending_live_event(self, pending_kind: str) -> None:
        broker = self._make_broker()
        polling, recovered = asyncio.Event(), asyncio.Event()
        first = ("run-123_event_1", ("values", 1))
        live_only = ("run-123_event_2", ("values", 2))
        cached = ("run-123_event_3", ("values", 3))
        end = ("run-123_event_4", ("end", {"status": "success"}))
        pending = {"end": end, "cached": cached, "live-only": live_only}[pending_kind]

        async def recover() -> list[tuple[str, Any]]:
            await polling.wait()
            recovered.set()
            return [first, cached, end]

        async def poll(**_kwargs: Any) -> dict[str, str]:
            polling.set()
            await recovered.wait()
            return {"type": "message", "data": json.dumps({"event_id": pending[0], "payload": pending[1]})}

        client = MagicMock(pubsub=MagicMock(return_value=AsyncMock(get_message=AsyncMock(side_effect=poll))))
        with (
            patch("aegra_api.services.redis_broker.redis_manager") as mock_rm,
            patch.object(broker, "_recover_terminal_replay", side_effect=recover),
        ):
            mock_rm.get_client.return_value = client
            async with asyncio.timeout(1):
                events = [event async for event in broker.aiter()]

        assert events == ([first, live_only, cached, end] if pending_kind == "live-only" else [first, cached, end])

    def test_terminal_recovery_filters_delivered_ids_without_losing_earlier_gaps(self) -> None:
        delivered = {"run-123_event_1", "run-123_event_3", "run-123_event_4"}
        missed = ("run-123_event_2", ("values", 2))
        end = ("run-123_event_5", ("end", {}))
        recovered = [("run-123_event_1", ("values", 1)), missed, ("run-123_event_4", ("values", 4)), end]

        assert _merge_terminal_replay(recovered, delivered, None) == [missed, end]

    async def test_live_terminal_event_waits_for_in_flight_replay_recovery(self) -> None:
        broker = self._make_broker()
        missed = ("run-123_event_1", ("values", 1))
        end = ("run-123_event_2", ("end", {"status": "success"}))
        recovery_started = asyncio.Event()

        async def slow_recover() -> list[tuple[str, Any]]:
            recovery_started.set()
            await asyncio.sleep(0.03)
            return [missed, end]

        async def poll(**_kwargs: Any) -> dict[str, str]:
            await recovery_started.wait()
            return {"type": "message", "data": json.dumps({"event_id": end[0], "payload": end[1]})}

        client = MagicMock(pubsub=MagicMock(return_value=AsyncMock(get_message=AsyncMock(side_effect=poll))))
        with (
            patch("aegra_api.services.redis_broker.redis_manager") as mock_rm,
            patch.object(broker, "_recover_terminal_replay", side_effect=slow_recover),
        ):
            mock_rm.get_client.return_value = client
            async with asyncio.timeout(1):
                events = [event async for event in broker.aiter()]

        assert events == [missed, end]

    async def test_live_terminal_event_rechecks_replay_after_empty_periodic_check(self) -> None:
        """An earlier empty periodic check must not hide events cached before live end."""
        broker = self._make_broker()
        missed = ("run-123_event_1", ("values", 1))
        end = ("run-123_event_2", ("end", {"status": "success"}))
        first_check_done = asyncio.Event()
        calls = 0

        async def recover() -> list[tuple[str, Any]]:
            nonlocal calls
            calls += 1
            if calls == 1:
                first_check_done.set()
                return []
            return [missed, end]

        async def poll(**_kwargs: Any) -> dict[str, str]:
            await first_check_done.wait()
            await asyncio.sleep(0)
            return {"type": "message", "data": json.dumps({"event_id": end[0], "payload": end[1]})}

        client = MagicMock(pubsub=MagicMock(return_value=AsyncMock(get_message=AsyncMock(side_effect=poll))))
        with (
            patch("aegra_api.services.redis_broker.redis_manager") as mock_rm,
            patch.object(broker, "_recover_terminal_replay", side_effect=recover),
        ):
            mock_rm.get_client.return_value = client
            async with asyncio.timeout(1):
                events = [event async for event in broker.aiter()]

        assert calls == 2
        assert events == [missed, end]

    async def test_live_terminal_event_waits_for_background_save_without_cancelling_on_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        broker = self._make_broker()
        missed = ("run-123_event_1", ("values", 1))
        end = ("run-123_event_2", ("end", {"status": "success"}))
        saved = asyncio.Event()

        async def fast_save() -> None:
            await asyncio.sleep(0.02)
            saved.set()

        async def recover() -> list[tuple[str, Any]]:
            return [missed, end] if saved.is_set() else []

        async def poll(**_kwargs: Any) -> dict[str, str]:
            await asyncio.sleep(0.005)
            return {"type": "message", "data": json.dumps({"event_id": end[0], "payload": end[1]})}

        broker._save_task = asyncio.create_task(fast_save())
        client = MagicMock(pubsub=MagicMock(return_value=AsyncMock(get_message=AsyncMock(side_effect=poll))))
        with (
            patch("aegra_api.services.redis_broker.redis_manager") as mock_rm,
            patch.object(broker, "_recover_terminal_replay", side_effect=recover),
        ):
            mock_rm.get_client.return_value = client
            async with asyncio.timeout(1):
                events = [event async for event in broker.aiter()]

        assert events == [missed, end]

        # On timeout, _save_task must remain alive (shielded) while an unfinished end_check is cancelled.
        broker2 = self._make_broker()
        monkeypatch.setattr("aegra_api.services.redis_broker._TERMINAL_REPLAY_WAIT_SECONDS", 0.02)
        save_cancelled = False

        async def slow_save() -> None:
            nonlocal save_cancelled
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                save_cancelled = True
                raise

        end_check_cancelled = asyncio.Event()

        async def slow_check() -> list[tuple[str, Any]]:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                end_check_cancelled.set()
                raise
            return []

        broker2._save_task = asyncio.create_task(slow_save())
        in_flight = asyncio.create_task(slow_check())
        completed_check: asyncio.Task[list[tuple[str, Any]]] = asyncio.create_task(
            asyncio.sleep(0, result=[missed, end])
        )
        await completed_check
        try:
            assert await broker2._reconcile_on_live_end(completed_check) == [missed, end]
            assert await broker2._reconcile_on_live_end(in_flight) == []
            assert end_check_cancelled.is_set()
            assert not broker2._save_task.done()
            assert not save_cancelled
        finally:
            broker2._save_task.cancel()
            await asyncio.gather(broker2._save_task, return_exceptions=True)

    async def test_subscribe_exits_cleanly_when_marked_finished_while_idle(self) -> None:
        broker = self._make_broker()

        async def poll(**_kwargs: Any) -> None:
            broker.mark_finished()
            return None

        client = MagicMock(
            pubsub=MagicMock(return_value=AsyncMock(get_message=AsyncMock(side_effect=poll))),
            lrange=AsyncMock(return_value=[]),
        )
        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = client
            async with asyncio.timeout(1):
                events = [event async for event in broker.aiter()]

        assert events == []

    def test_mark_finished(self) -> None:
        broker = self._make_broker()
        broker.mark_finished()
        assert broker.is_finished()

    def test_is_finished_default_false(self) -> None:
        broker = self._make_broker()
        assert not broker.is_finished()


class TestRedisBrokerManager:
    """Test RedisBrokerManager class"""

    def _make_manager(self) -> RedisBrokerManager:
        return RedisBrokerManager()

    def test_get_or_create_broker_creates_new(self) -> None:
        manager = self._make_manager()
        broker = manager.get_or_create_broker("run-123")

        assert broker is not None
        assert broker.run_id == "run-123"

    def test_get_or_create_broker_returns_existing(self) -> None:
        manager = self._make_manager()
        broker1 = manager.get_or_create_broker("run-123")
        broker2 = manager.get_or_create_broker("run-123")

        assert broker1 is broker2

    def test_get_or_create_different_runs(self) -> None:
        manager = self._make_manager()
        broker1 = manager.get_or_create_broker("run-123")
        broker2 = manager.get_or_create_broker("run-456")

        assert broker1 is not broker2

    def test_get_existing_broker(self) -> None:
        manager = self._make_manager()
        created = manager.get_or_create_broker("run-123")
        retrieved = manager.get_broker("run-123")

        assert retrieved is created

    def test_get_nonexistent_broker_returns_none(self) -> None:
        manager = self._make_manager()
        broker = manager.get_broker("nonexistent")

        assert broker is None

    def test_cleanup_broker(self) -> None:
        manager = self._make_manager()
        broker = manager.get_or_create_broker("run-123")
        manager.cleanup_broker("run-123")

        assert broker.is_finished()
        assert "run-123" not in manager._brokers

    def test_remove_broker(self) -> None:
        manager = self._make_manager()
        manager.get_or_create_broker("run-123")
        manager.remove_broker("run-123")

        assert "run-123" not in manager._brokers

    def test_remove_nonexistent_broker(self) -> None:
        manager = self._make_manager()
        manager.remove_broker("nonexistent")

    def test_broker_has_correct_keys(self) -> None:
        """Test that created brokers have correct cache and counter keys"""
        manager = self._make_manager()
        broker = manager.get_or_create_broker("run-123")

        assert broker._cache_key == "aegra:run:cache:run-123"
        assert broker._channel == "aegra:run:run-123"
        assert broker._counter_key == "aegra:run:counter:run-123"

    @pytest.mark.asyncio
    async def test_get_event_sequence_reads_from_redis(self) -> None:
        """Test that get_event_sequence reads the INCR counter from Redis"""
        manager = self._make_manager()
        mock_client = AsyncMock()
        mock_client.get.return_value = "42"

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            result = await manager.get_event_sequence("run-123")

        assert result == 42
        mock_client.get.assert_awaited_once_with("aegra:run:counter:run-123")

    @pytest.mark.asyncio
    async def test_get_event_sequence_returns_zero_when_no_counter(self) -> None:
        """Test that get_event_sequence returns 0 when no counter exists"""
        manager = self._make_manager()
        mock_client = AsyncMock()
        mock_client.get.return_value = None

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            result = await manager.get_event_sequence("run-123")

        assert result == 0

    @pytest.mark.asyncio
    async def test_get_event_sequence_handles_redis_error(self) -> None:
        """Test that get_event_sequence returns 0 on Redis error"""
        manager = self._make_manager()
        mock_client = AsyncMock()
        mock_client.get.side_effect = RedisConnectionError("Redis down")

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            result = await manager.get_event_sequence("run-123")

        assert result == 0

    @pytest.mark.asyncio
    async def test_durable_sequence_helpers_handle_non_cluster_and_db_errors(self) -> None:
        manager = self._make_manager()
        standalone = MagicMock()
        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = standalone
            await manager.start_run_sequence("run-123", "user-1")
        assert "run-123" not in manager._sequence_users

        cluster = MagicMock(spec=RedisCluster)
        cluster.execute_command = AsyncMock(side_effect=RedisConnectionError("down"))
        cluster.lrange = AsyncMock(return_value=[])
        with (
            patch("aegra_api.services.redis_broker.redis_manager") as mock_rm,
            patch("aegra_api.services.redis_broker.read_event_sequence", AsyncMock(side_effect=OSError("db read"))),
            patch(
                "aegra_api.services.redis_broker.reserve_event_sequence", AsyncMock(side_effect=OSError("db reserve"))
            ),
            patch("aegra_api.services.redis_broker.record_event_sequence", AsyncMock(side_effect=OSError("db record"))),
        ):
            mock_rm.get_client.return_value = cluster
            event_id = await manager.allocate_event_id("run-123", user_id="user-1")
            assert manager._sequence_users["run-123"] == "user-1"
            assert extract_event_sequence(event_id) > 0
            await manager._record_unreplayed_sequence("run-123", 10)

    @pytest.mark.asyncio
    async def test_two_workers_counter_and_fallback_never_collide_same_millisecond(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Clock-scale Redis counter allocations (even) and Postgres fallbacks (odd) stay disjoint."""
        now_ms = 1_800_000_000_000
        monkeypatch.setattr("aegra_api.services.redis_broker.time.time", lambda: now_ms / 1000.0)
        worker_a, worker_b = self._make_manager(), self._make_manager()
        shared_counter = _ReplayShard()
        shared_counter.down = False
        shared_counter.counter = now_ms - 1
        broken_counter = _ReplayShard()
        broken_counter.down = False
        broken_counter.counter_down = True

        durable = {"high_water": 0}

        async def _read(_run_id: str, _user_id: str) -> int:
            return durable["high_water"]

        async def _reserve(_run_id: str, _user_id: str, minimum: int) -> int:
            nxt = max(durable["high_water"] + 1, minimum)
            if nxt % 2 == 0:
                nxt += 1
            durable["high_water"] = nxt
            return nxt

        with (
            patch("aegra_api.services.redis_broker.read_event_sequence", side_effect=_read),
            patch("aegra_api.services.redis_broker.reserve_event_sequence", side_effect=_reserve),
            patch("aegra_api.services.redis_broker.redis_manager") as mock_rm,
        ):
            mock_rm.get_client.return_value = shared_counter.client
            id_a = await worker_a.allocate_event_id("run-123", user_id="user-1")
            mock_rm.get_client.return_value = broken_counter.client
            id_b = await worker_b.allocate_event_id("run-123", user_id="user-1")

        seq_a = extract_event_sequence(id_a)
        seq_b = extract_event_sequence(id_b)
        assert id_a != id_b
        assert seq_a % 2 == 0
        assert seq_b % 2 == 1

    @pytest.mark.asyncio
    async def test_request_cancel_publishes_to_redis(self) -> None:
        """Test that request_cancel publishes cancel command to Redis"""
        manager = self._make_manager()
        mock_client = MagicMock()
        mock_client.publish = AsyncMock()

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = mock_client

            await manager.request_cancel("run-123", "cancel")

            mock_client.publish.assert_awaited_once()
            channel, message = mock_client.publish.call_args[0]
            assert channel == "aegra:run:cancel"
            payload = json.loads(message)
            assert payload == {
                "run_id": "run-123",
                "action": "cancel",
                "emit_end_event": True,
                "origin": manager._instance_id,
            }

    @pytest.mark.asyncio
    async def test_request_cancel_cancels_locally_when_publish_fails(self) -> None:
        """A run on this instance is cancelled even while Redis is unreachable"""
        manager = self._make_manager()
        mock_client = MagicMock()
        mock_client.publish = AsyncMock(side_effect=RedisConnectionError("Redis down"))

        with (
            patch("aegra_api.services.redis_broker.redis_manager") as mock_rm,
            patch.object(manager, "_execute_cancel", new_callable=AsyncMock) as mock_exec,
        ):
            mock_rm.get_client.return_value = mock_client

            await manager.request_cancel("run-123", "cancel")

            mock_exec.assert_awaited_once_with("run-123", emit_end_event=True)

    @pytest.mark.asyncio
    async def test_execute_cancel_cancels_local_task(self) -> None:
        """Test that _execute_cancel cancels a locally-owned task"""
        manager = self._make_manager()
        mock_task = MagicMock()
        mock_task.done.return_value = False

        mock_broker = MagicMock()
        mock_broker.is_finished.return_value = False
        mock_broker.put = AsyncMock()

        with (
            patch.dict("aegra_api.core.active_runs.active_runs", {"run-123": mock_task}, clear=True),
            patch("aegra_api.services.redis_broker.explicit_run_cancellations", set()) as cancellations,
            patch.object(manager, "get_or_create_broker", return_value=mock_broker),
            patch.object(manager, "allocate_event_id", new_callable=AsyncMock, return_value="run-123_event_6"),
        ):
            await manager._execute_cancel("run-123")

            mock_task.cancel.assert_called_once()
            mock_broker.put.assert_awaited_once()
            assert cancellations == {"run-123"}

    @pytest.mark.asyncio
    async def test_allocated_sequence_stays_above_a_fallback_id(self) -> None:
        """Once the counter is back it is lifted past the timestamp id, for every instance."""
        manager = self._make_manager()
        counter = {"value": 4}

        async def _incrby(_key: str, amount: int = 1) -> int:
            counter["value"] += amount
            return counter["value"]

        client = MagicMock(
            expire=AsyncMock(), incr=AsyncMock(side_effect=_incrby), incrby=_incrby, lrange=AsyncMock(return_value=[])
        )

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = client
            before = extract_event_sequence(await manager.allocate_event_id("run-123"))
            client.incr.side_effect = RedisConnectionError("counter shard down")
            outage = [extract_event_sequence(await manager.allocate_event_id("run-123")) for _ in range(3)]
            client.incr.side_effect = _incrby
            after = extract_event_sequence(await manager.allocate_event_id("run-123"))

        assert before == 5
        assert [before, *outage, after] == sorted({before, *outage, after})
        assert counter["value"] == after

    async def test_concurrent_allocations_wait_for_the_fallback_to_complete(self) -> None:
        manager = self._make_manager()
        fallback_started = asyncio.Event()
        permit_fallback = asyncio.Event()

        async def _fallback(_run_id: str, last: int, _owner: str | None) -> int:
            fallback_started.set()
            await permit_fallback.wait()
            return last + 10

        with (
            patch("aegra_api.services.redis_broker.redis_manager"),
            patch.object(
                manager,
                "_last_sequence",
                new_callable=AsyncMock,
                side_effect=lambda run, _: manager._last_sequences.get(run, 1),
            ),
            patch.object(
                manager,
                "_next_sequence",
                new_callable=AsyncMock,
                side_effect=[RedisConnectionError("counter down"), 12],
            ) as allocate,
            patch.object(manager, "_fallback_sequence", side_effect=_fallback),
        ):
            first = asyncio.create_task(manager.allocate_event_id("run-123"))
            await fallback_started.wait()
            second = asyncio.create_task(manager.allocate_event_id("run-123"))
            await asyncio.sleep(0)
            try:
                allocate.assert_awaited_once_with("run-123", 1)
            finally:
                permit_fallback.set()
                ids = await asyncio.gather(first, second)

        assert [extract_event_sequence(event_id) for event_id in ids] == [11, 12]

    @pytest.mark.parametrize("clock_lead_seconds", [0, 30])
    @pytest.mark.asyncio
    async def test_sequence_passes_a_fallback_id_the_replay_buffer_cannot_show(self, clock_lead_seconds: int) -> None:
        """A worker taking the run over must not read an unreachable buffer as an empty one, even when
        the clock of the previous worker was ahead.
        """
        manager = self._make_manager()
        previous_id = int((time.time() + clock_lead_seconds) * 1000)
        counter = {"value": 5}

        async def _incrby(_key: str, amount: int = 1) -> int:
            counter["value"] += amount
            return counter["value"]

        client = MagicMock(
            expire=AsyncMock(),
            incr=_incrby,
            incrby=_incrby,
            lrange=AsyncMock(side_effect=RedisConnectionError("replay shard down")),
        )

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = client
            sequences = [extract_event_sequence(await manager.allocate_event_id("run-123")) for _ in range(2)]

        assert previous_id < sequences[0] < sequences[1]
        assert counter["value"] == sequences[1], "the next worker must see the lifted counter"

    @pytest.mark.parametrize("replay_down", [False, True])
    @pytest.mark.asyncio
    async def test_fallback_id_passes_one_from_a_worker_whose_clock_is_ahead(self, replay_down: bool) -> None:
        """The counter is still down when the run is taken over, so both workers number by time."""
        manager = self._make_manager()
        previous_id = int((time.time() + 30) * 1000)
        stored = [json.dumps({"event_id": generate_event_id("run-123", previous_id), "payload": ["values", {}]})]
        client = MagicMock(
            incr=AsyncMock(side_effect=RedisConnectionError("counter shard down")),
            lrange=AsyncMock(side_effect=RedisConnectionError("down") if replay_down else None, return_value=stored),
        )

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = client
            sequences = [extract_event_sequence(await manager.allocate_event_id("run-123")) for _ in range(2)]

        assert previous_id < sequences[0] < sequences[1]

    @pytest.mark.asyncio
    async def test_sequence_passes_a_fallback_id_issued_while_the_counter_answered(self) -> None:
        manager = self._make_manager()
        counter = {"value": 5}
        fallback_id = int(time.time() * 1000)

        async def _incrby(_key: str, amount: int = 1) -> int:
            counter["value"] += amount
            return counter["value"]

        async def _incr_during_a_fallback(key: str) -> int:
            manager._last_sequences["run-123"] = fallback_id
            return await _incrby(key)

        client = MagicMock(
            expire=AsyncMock(), incr=_incr_during_a_fallback, incrby=_incrby, lrange=AsyncMock(return_value=[])
        )

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = client
            sequence = extract_event_sequence(await manager.allocate_event_id("run-123"))

        assert sequence == fallback_id + 1

    def test_cleanup_forgets_the_last_sequence(self) -> None:
        manager = self._make_manager()
        manager._last_sequences.update({"run-1": 7, "run-2": 7})

        manager.cleanup_broker("run-1")
        manager.remove_broker("run-2")

        assert manager._last_sequences == {}

    @pytest.mark.asyncio
    async def test_execute_cancel_can_leave_terminal_signaling_to_api(self) -> None:
        manager = self._make_manager()
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mock_broker = MagicMock()
        mock_broker.put = AsyncMock()

        with (
            patch.dict("aegra_api.core.active_runs.active_runs", {"run-123": mock_task}, clear=True),
            patch("aegra_api.services.redis_broker.explicit_run_cancellations", set()) as cancellations,
            patch.object(manager, "get_or_create_broker", return_value=mock_broker),
        ):
            await manager._execute_cancel("run-123", emit_end_event=False)

        mock_task.cancel.assert_called_once()
        mock_broker.put.assert_not_awaited()
        assert cancellations == {"run-123"}

    @pytest.mark.asyncio
    async def test_execute_cancel_ignores_missing_task(self) -> None:
        """Test that _execute_cancel does nothing when task not found locally"""
        manager = self._make_manager()

        with patch.dict("aegra_api.core.active_runs.active_runs", {}, clear=True):
            await manager._execute_cancel("run-123")
            # Should not raise

    @pytest.mark.asyncio
    async def test_start_and_stop(self) -> None:
        """Test start creates listener task and stop cancels it"""
        manager = self._make_manager()

        with patch.object(manager, "_listen_for_cancel_commands", new_callable=AsyncMock):
            await manager.start()
            assert manager._running is True
            assert manager._listener_task is not None

            await manager.stop()
            assert manager._running is False


class TestCancelBroadcastOrigin:
    @pytest.mark.asyncio
    async def test_listener_skips_its_own_broadcast_and_obeys_other_instances(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """request_cancel() already cancelled the run here. A second cancel would hit its cleanup."""
        manager = RedisBrokerManager()
        manager._running = True
        own = {"run_id": "own", "origin": manager._instance_id}
        # An instance that runs an older version sends no origin.
        messages = [own, {"run_id": "other", "origin": "another-instance"}, {"run_id": "older"}]

        async def _get_message(**_kwargs: Any) -> dict[str, Any]:
            data = messages.pop(0)
            manager._running = bool(messages)
            return {"type": "message", "data": json.dumps(data)}

        @contextlib.asynccontextmanager
        async def _fake_subscribed(_channel: str, **_kwargs: Any) -> AsyncIterator[MagicMock]:
            yield MagicMock(get_message=_get_message)

        monkeypatch.setattr(redis_broker_module, "_subscribed", _fake_subscribed)
        execute = AsyncMock()
        monkeypatch.setattr(manager, "_execute_cancel", execute)

        await manager._subscribe_and_handle_cancels()

        assert [call.args[0] for call in execute.await_args_list] == ["other", "older"]


class _ReplayShard:
    """Holds one replay list, records the event ids of each write, and fails while it is down.
    The counter is on another shard, with an outage of its own.
    """

    def __init__(self) -> None:
        self.down = True
        self.counter = 0
        self.counter_down = False
        self.counter_expiring = False
        self.messages: list[str] = []
        self.writes: list[list[str]] = []
        self.published = 0
        self.client = MagicMock(
            spec=RedisCluster,
            execute_command=self._execute,
            lrange=self._lrange,
        )

    @property
    def event_ids(self) -> list[str]:
        return self._ids(self.messages)

    @staticmethod
    def _ids(messages: Sequence[str]) -> list[str]:
        return [json.loads(message)["event_id"] for message in messages]

    async def _lrange(self, _key: str, start: int, _end: int) -> list[str]:
        if self.down:
            raise RedisConnectionError("replay shard down")
        return self.messages[start:]

    async def _execute(self, command: str, *args: Any) -> int:
        if command != "EVAL":
            self.published += 1
            return 1
        await asyncio.sleep(0)
        script, _key_count, _key, *arguments = args
        if script == _CLUSTER_COUNTER_SCRIPT:
            if self.counter_down:
                raise RedisConnectionError("counter shard down")
            minimum, increment, _ttl = arguments
            inc = int(increment)
            nxt = max(self.counter, int(minimum)) + inc
            if inc > 0 and nxt >= 1_000_000_000_000 and nxt % 2 == 1:
                nxt += 1
            self.counter = nxt
            self.counter_expiring = True
            return self.counter
        if self.down:
            raise RedisConnectionError("replay shard down")
        messages = arguments[2:]
        if script == _CLUSTER_MERGE_SCRIPT:
            self.messages = merge_replay(self.messages, messages)
        else:
            self.messages.extend(messages)
        self.writes.append(self._ids(messages))
        return 1


@pytest.mark.parametrize(("stored", "missed", "expected"), MERGE_CASES.values(), ids=MERGE_CASES)
def test_merge_stand_in_follows_the_cases_the_script_is_checked_against(
    stored: list[str], missed: list[str], expected: list[str]
) -> None:
    assert merge_replay(stored, missed) == expected


class TestSavingMissedEvents:
    """Events a cluster could not store are saved in the background once their shard is back."""

    @pytest.fixture
    async def shard(self, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_ReplayShard]:
        shard = _ReplayShard()
        monkeypatch.setattr(redis_broker_module, "_PUT_MAX_ATTEMPTS", 1)
        monkeypatch.setattr(redis_broker_module, "_SAVE_RETRY_SECONDS", 0.001)
        monkeypatch.setattr(redis_broker_module, "redis_manager", MagicMock(get_client=lambda: shard.client))
        yield shard
        await RedisBrokerManager().stop()

    async def _put(self, broker: RedisRunBroker, *numbers: int) -> None:
        for number in numbers:
            await broker.put(f"run-1_event_{number}", ("values", number))

    async def _finish_saving(self, broker: RedisRunBroker) -> None:
        async with asyncio.timeout(5):
            while broker._unsaved:
                await asyncio.sleep(0.001)

    @pytest.fixture
    def broker(self) -> RedisRunBroker:
        return RedisRunBroker("run-1", "channel", "cache", "counter")

    @pytest.mark.asyncio
    async def test_only_the_first_event_waits_for_a_shard_that_is_down(
        self, shard: _ReplayShard, broker: RedisRunBroker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(redis_broker_module, "_SAVE_RETRY_SECONDS", 60)
        write = AsyncMock(wraps=broker._cache_event)
        monkeypatch.setattr(broker, "_cache_event", write)

        await self._put(broker, 1, 2, 3)

        write.assert_awaited_once()
        assert shard.published == 3

    @pytest.mark.asyncio
    async def test_missed_events_are_saved_in_order_and_in_batches(
        self, shard: _ReplayShard, broker: RedisRunBroker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(redis_broker_module, "_CLUSTER_APPEND_BATCH", 2)
        await self._put(broker, 1, 2, 3)

        shard.down = False
        await self._finish_saving(broker)
        await self._put(broker, 4)

        assert shard.writes == [["run-1_event_1", "run-1_event_2"], ["run-1_event_3"], ["run-1_event_4"]]

    @pytest.mark.asyncio
    async def test_queue_overflowing_during_a_save_loses_only_the_oldest(
        self, shard: _ReplayShard, broker: RedisRunBroker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The queue drops its oldest event to take a new one, which must not count as a saved one."""
        broker._unsaved = deque(maxlen=2)
        monkeypatch.setattr(redis_broker_module, "_CLUSTER_APPEND_BATCH", 1)
        await self._put(broker, 1, 2)
        append = shard.client.execute_command

        async def _append_while_the_run_goes_on(command: str, *args: Any) -> int:
            reply = await append(command, *args)
            if command == "EVAL" and len(shard.writes) == 1:
                await self._put(broker, 3)
            return reply

        shard.client.execute_command = _append_while_the_run_goes_on
        shard.down = False
        await self._finish_saving(broker)

        assert shard.writes == [["run-1_event_1"], ["run-1_event_2"], ["run-1_event_3"]]

    @pytest.mark.asyncio
    async def test_events_are_written_the_way_the_merge_script_reads_them(
        self, shard: _ReplayShard, broker: RedisRunBroker
    ) -> None:
        """The script matches on the raw text, so another key order or spacing would break the sorting."""
        shard.down = False

        await self._put(broker, 7)

        assert shard.messages == [replay_message(7)]

    @pytest.mark.asyncio
    async def test_missed_event_goes_before_later_ones_from_another_worker(
        self, shard: _ReplayShard, broker: RedisRunBroker
    ) -> None:
        shard.messages = [replay_message(1)]
        await self._put(broker, 2, 4)
        shard.messages += [replay_message(3), replay_message(5)]

        shard.down = False
        await self._finish_saving(broker)

        assert shard.event_ids == [f"run-1_event_{number}" for number in range(1, 6)]

    @pytest.mark.parametrize("end_number", [1, 9])
    @pytest.mark.asyncio
    async def test_end_event_from_another_worker_stays_last(
        self, shard: _ReplayShard, broker: RedisRunBroker, end_number: int
    ) -> None:
        """Subscribers detect a finished run by its last buffered event, whatever its sequence is."""
        await self._put(broker, 2)
        shard.messages = [replay_message(end_number, "end")]

        shard.down = False
        await self._finish_saving(broker)

        assert shard.event_ids == ["run-1_event_2", f"run-1_event_{end_number}"]

    @pytest.mark.asyncio
    async def test_events_are_saved_while_another_worker_never_stops_writing(
        self, shard: _ReplayShard, broker: RedisRunBroker
    ) -> None:
        """The other worker writes between any two commands, so a save must not depend on what it read before."""
        shard.messages = [replay_message(1), replay_message(4)]
        await self._put(broker, 2, 3)
        read, execute = shard.client.lrange, shard.client.execute_command
        later = itertools.count(5)

        async def _read_then_write_elsewhere(*args: Any) -> list[str]:
            messages = await read(*args)
            shard.messages.append(replay_message(next(later)))
            return messages

        async def _execute_then_write_elsewhere(*args: Any) -> int:
            reply = await execute(*args)
            shard.messages.append(replay_message(next(later)))
            return reply

        shard.client.lrange = _read_then_write_elsewhere
        shard.client.execute_command = _execute_then_write_elsewhere
        shard.down = False
        await self._finish_saving(broker)

        assert shard.event_ids == [f"run-1_event_{number}" for number in range(1, next(later))]

    @pytest.mark.asyncio
    async def test_save_that_lost_its_reply_does_not_repeat_the_events(
        self, shard: _ReplayShard, broker: RedisRunBroker
    ) -> None:
        await self._put(broker, 1, 2)
        execute = shard.client.execute_command

        async def _apply_without_a_reply(command: str, *args: Any) -> int:
            await execute(command, *args)
            if args[0] == _CLUSTER_MERGE_SCRIPT:
                shard.client.execute_command = execute
                raise RedisConnectionError("connection lost before the reply")
            return 1

        shard.client.execute_command = _apply_without_a_reply
        shard.down = False
        await self._finish_saving(broker)

        assert shard.event_ids == ["run-1_event_1", "run-1_event_2"]

    @pytest.mark.parametrize(("counter", "expected"), [(0, 7), (3, 7), (7, 7), (9, 9)])
    @pytest.mark.asyncio
    async def test_save_brings_the_counter_up_to_its_events_but_never_back(
        self, shard: _ReplayShard, broker: RedisRunBroker, counter: int, expected: int
    ) -> None:
        shard.counter = counter
        await self._put(broker, 7, 5)

        shard.down = False
        await self._finish_saving(broker)

        assert shard.counter == expected
        assert shard.counter_expiring

    @pytest.mark.asyncio
    async def test_replay_recovers_while_the_counter_shard_is_down(
        self, shard: _ReplayShard, broker: RedisRunBroker
    ) -> None:
        shard.counter_down = True
        await self._put(broker, 1)

        shard.down = False
        await self._finish_saving(broker)

        assert (shard.event_ids, shard.counter) == (["run-1_event_1"], 0)

    @pytest.mark.asyncio
    async def test_expired_events_are_not_saved_when_the_shard_comes_back(
        self, shard: _ReplayShard, broker: RedisRunBroker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Storing them would also give the whole buffer a new expiry."""
        monkeypatch.setattr(redis_broker_module, "_SAVE_RETRY_SECONDS", 0.05)
        await self._put(broker, 1)
        await asyncio.sleep(0.01)

        broker._save_deadline = asyncio.get_running_loop().time()
        shard.down = False
        await self._finish_saving(broker)

        assert shard.writes == []

    @pytest.mark.asyncio
    async def test_saving_stops_when_the_events_would_have_expired(
        self, shard: _ReplayShard, broker: RedisRunBroker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(redis_broker_module, "_REPLAY_TTL_SECONDS", 0.02)
        await self._put(broker, 1)

        await self._finish_saving(broker)
        shard.down = False
        await self._put(broker, 2)

        assert shard.writes == [["run-1_event_2"]]

    @pytest.mark.asyncio
    async def test_stopping_the_manager_ends_the_saving(self, shard: _ReplayShard, broker: RedisRunBroker) -> None:
        await self._put(broker, 1)
        assert redis_broker_module._save_tasks

        await RedisBrokerManager().stop()

        assert not redis_broker_module._save_tasks


class TestRedisClusterBroker:
    """Test RedisRunBroker and RedisBrokerManager compatibility with RedisCluster."""

    @pytest.mark.asyncio
    async def test_replay_write_is_one_atomic_command_on_cluster(self) -> None:
        """Append, trim and expiry reach the server together, on a single key."""
        broker = RedisRunBroker(
            "run-cluster", "aegra:run:run-cluster", "aegra:run:cache:run-cluster", "aegra:run:counter:run-cluster"
        )
        cluster_client = MagicMock(spec=RedisCluster)
        cluster_client.execute_command = AsyncMock()
        # Simulate redis<8.0 RedisCluster where .publish() does not exist.
        del cluster_client.publish

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = cluster_client

            await broker.put("evt-1", ("values", {"ok": True}))

        write, publish = (call.args for call in cluster_client.execute_command.await_args_list)
        command, script, key_count, key, start, ttl, message = write
        # One key: the counter can live on another shard, whose outage must not fail this write.
        assert (command, key_count, key) == ("EVAL", 1, "aegra:run:cache:run-cluster")
        assert all(name in script for name in ("RPUSH", "LTRIM", "EXPIRE"))
        assert (start, ttl) == (-_REPLAY_MAX_EVENTS, _REPLAY_TTL_SECONDS)
        assert publish == ("PUBLISH", "aegra:run:run-cluster", message)

    @pytest.mark.asyncio
    async def test_publish_moves_to_another_node_when_the_channel_shard_is_down(self) -> None:
        cluster_client = MagicMock(spec=RedisCluster)
        cluster_client.execute_command = AsyncMock(side_effect=[RedisConnectionError("shard down"), 1])

        await _publish(cluster_client, "aegra:run:run-1", "message")

        first, second = cluster_client.execute_command.await_args_list
        assert first.args == second.args == ("PUBLISH", "aegra:run:run-1", "message")
        assert "target_nodes" not in first.kwargs
        assert second.kwargs == {"target_nodes": RedisCluster.RANDOM}

    @pytest.mark.asyncio
    async def test_request_cancel_falls_back_to_execute_command_on_cluster(self) -> None:
        """Cancel broadcasts work on redis<8.0 RedisCluster via execute_command('PUBLISH', ...)."""
        manager = RedisBrokerManager()
        cluster_client = MagicMock(spec=RedisCluster)
        cluster_client.execute_command = AsyncMock()
        del cluster_client.publish

        with patch("aegra_api.services.redis_broker.redis_manager") as mock_rm:
            mock_rm.get_client.return_value = cluster_client

            await manager.request_cancel("run-cluster")

        cluster_client.execute_command.assert_awaited_once()
        assert cluster_client.execute_command.call_args.args[:2] == ("PUBLISH", "aegra:run:cancel")

    @pytest.mark.asyncio
    async def test_put_handles_redis_cluster_exception_gracefully(self) -> None:
        """RedisClusterException is caught and retried like RedisError."""
        broker = RedisRunBroker(
            "run-cluster", "aegra:run:run-cluster", "aegra:run:cache:run-cluster", "aegra:run:counter:run-cluster"
        )

        def _execute(command: str, *_args: Any) -> None:
            if command == "EVAL":
                raise RedisClusterException("cluster down")

        cluster_client = MagicMock(spec=RedisCluster)
        cluster_client.execute_command = AsyncMock(side_effect=_execute)
        del cluster_client.publish

        with (
            patch("aegra_api.services.redis_broker.redis_manager") as mock_rm,
            patch("aegra_api.services.redis_broker.asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_rm.get_client.return_value = cluster_client

            await broker.put("evt-end", ("end", {"status": "error"}))

        # Any live node relays the channel, so a lost replay write does not cost the live event.
        commands = [call.args[0] for call in cluster_client.execute_command.await_args_list]
        assert commands == ["EVAL"] * _PUT_MAX_ATTEMPTS + ["PUBLISH"]
        assert broker.is_finished() is True

    @pytest.mark.asyncio
    async def test_subscriber_ignores_the_default_node(self) -> None:
        """redis-py keeps a dead default node until a command fails on it; a subscriber must not."""
        cluster_client = MagicMock(spec=RedisCluster)
        cluster_client.get_default_node.return_value = ClusterNode("127.0.0.1", 6379)
        cluster_client.get_random_node.return_value = ClusterNode("127.0.0.1", 6380)

        pool = _cluster_pubsub_pool(await _pick_live_node(cluster_client))
        redis_broker_module._cluster_pubsub_pools.discard(pool)

        assert pool.connection_kwargs["port"] == 6380

    @pytest.mark.asyncio
    async def test_empty_topology_is_reported_as_a_connection_error(self) -> None:
        cluster_client = MagicMock(spec=RedisCluster)
        cluster_client.get_nodes.return_value = []

        with pytest.raises(RedisConnectionError, match="No cluster nodes"):
            await _pick_live_node(cluster_client)

    @pytest.mark.asyncio
    async def test_cluster_subscriptions_are_capped_and_free_their_slot(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings.redis, "REDIS_MAX_CONNECTIONS", 1)
        cluster_client = MagicMock(spec=RedisCluster)
        cluster_client.get_random_node.return_value = ClusterNode("127.0.0.1", 6379)
        monkeypatch.setattr(redis_broker_module, "redis_manager", MagicMock(get_client=lambda: cluster_client))
        monkeypatch.setattr(PubSub, "subscribe", AsyncMock())

        async with _subscribed("first"):
            with pytest.raises(RedisConnectionError, match="Too many pub/sub connections"):
                async with _subscribed("second"):
                    pytest.fail("subscribed past REDIS_MAX_CONNECTIONS")

        async with _subscribed("third"):
            pass

    @pytest.mark.asyncio
    async def test_concurrent_subscribers_cannot_slip_past_the_cap(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Picking a node awaits, so every subscriber reaches the cap check before any has finished."""
        monkeypatch.setattr(settings.redis, "REDIS_MAX_CONNECTIONS", 2)
        cluster_client = MagicMock(spec=RedisCluster)
        cluster_client.get_random_node.return_value = ClusterNode("127.0.0.1", 6379)
        cluster_client.execute_command = AsyncMock(side_effect=lambda *_args, **_kwargs: asyncio.sleep(0))
        monkeypatch.setattr(redis_broker_module, "redis_manager", MagicMock(get_client=lambda: cluster_client))
        monkeypatch.setattr(PubSub, "subscribe", AsyncMock())
        release = asyncio.Event()

        async def _hold(channel: str) -> None:
            async with _subscribed(channel):
                await release.wait()

        tasks = [asyncio.create_task(_hold(f"channel-{index}")) for index in range(5)]
        _, pending = await asyncio.wait(tasks, timeout=0.2)
        release.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)

        assert len(pending) == 2
        assert sum(isinstance(result, RedisConnectionError) for result in results) == 3

    @pytest.mark.asyncio
    async def test_subscribed_on_cluster_closes_owned_pool(self) -> None:
        mock_pubsub = MagicMock()
        mock_pubsub.subscribe = AsyncMock()
        mock_pubsub.aclose = AsyncMock()
        mock_pubsub.connection = MagicMock()
        mock_pubsub.connection.disconnect = AsyncMock()

        mock_pool = MagicMock()
        mock_pool.disconnect = AsyncMock()

        cluster_client = MagicMock(spec=RedisCluster)

        with (
            patch("aegra_api.services.redis_broker.redis_manager") as mock_rm,
            patch("aegra_api.services.redis_broker._cluster_pubsub_pool", return_value=mock_pool),
            patch("aegra_api.services.redis_broker._ClusterPubSub", return_value=mock_pubsub),
        ):
            mock_rm.get_client.return_value = cluster_client

            async with _subscribed("aegra:run:run-cluster") as pubsub:
                assert pubsub is mock_pubsub

        mock_pubsub.subscribe.assert_awaited_once_with("aegra:run:run-cluster")
        mock_pubsub.connection.disconnect.assert_awaited_once_with(nowait=True)
        mock_pubsub.aclose.assert_awaited_once()
        mock_pool.disconnect.assert_awaited_once()
