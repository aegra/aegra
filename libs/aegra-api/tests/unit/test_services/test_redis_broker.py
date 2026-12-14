"""Unit tests for RedisRunBroker and RedisBrokerManager"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import NoPermissionError

from aegra_api.core import redis_manager as redis_manager_module
from aegra_api.core.active_runs import RunAttempt
from aegra_api.core.redis_manager import RedisManager
from aegra_api.services.redis_broker import (
    RedisBrokerManager,
    RedisRunBroker,
    _deserialize_payload,
    _serialize_payload,
)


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

    @pytest.mark.parametrize("mode", ["offline", "denied", "unverifiable"])
    async def test_worker_suppresses_unsafe_writes(self, mode: str) -> None:
        manager = RedisBrokerManager()
        client = MagicMock()
        client.publish = AsyncMock()
        script = AsyncMock(return_value="open")
        client.register_script.return_value = script
        if mode == "offline":
            script.side_effect = RedisConnectionError("offline")
        elif mode == "denied":
            script.side_effect = NoPermissionError("scripting denied")

        with (
            patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=client),
            patch("aegra_api.services.redis_broker.db_manager.lg_pool", None),
        ):
            await manager.publish(
                "run", ("messages", "token"), attempt=RunAttempt("run", "worker"), thread_id="thread", user_id="owner"
            )

        assert script.await_count == 1
        client.publish.assert_not_awaited()
        client.pipeline.assert_not_called()
        assert not manager.get_or_create_broker("run").is_finished()

    @pytest.mark.parametrize("retry_result", [0, 1])
    async def test_warns_only_when_revision_conflict_persists_after_refresh(self, retry_result: int) -> None:
        broker = self._make_broker()
        attempt = RunAttempt(broker.run_id, "worker", stream_revision="remembered")
        authorize = AsyncMock(return_value=True)
        script = AsyncMock(side_effect=[0, "fresh", retry_result])

        with (
            patch("aegra_api.services.redis_broker.redis_manager.get_client") as get_client,
            patch("aegra_api.services.redis_broker.logger") as log,
        ):
            get_client.return_value.register_script.return_value = script
            await broker._append([("messages", "token")], authorize=authorize, attempt=attempt)

        assert authorize.await_count == 2
        assert script.await_count == 3
        if retry_result == 0:
            assert attempt.stream_revision is None
            log.warning.assert_called_once_with("Stream event dropped after revision conflicts", run_id=broker.run_id)
        else:
            log.warning.assert_not_called()

    async def test_unavailable_redis_cannot_block_terminal_cleanup(self) -> None:
        manager = RedisBrokerManager()
        client = MagicMock()
        client.register_script.return_value = AsyncMock(side_effect=RedisConnectionError("offline"))
        with patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=client):
            await manager.finish("run", "success")
            assert manager.get_or_create_broker("run").is_finished()
            assert len(manager._reseal_tasks) == 1
            await manager.stop()
        assert not manager._reseal_tasks

    async def test_unconfirmed_seal_is_retried_until_redis_accepts_it(self) -> None:
        manager = RedisBrokerManager()
        client = MagicMock()
        offline = RedisConnectionError("offline")
        script = AsyncMock(side_effect=[offline, offline, offline, 1])
        client.register_script.return_value = script
        with (
            patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=client),
            patch("aegra_api.services.redis_broker._backoff_delay", return_value=0),
        ):
            await manager.finish("run", "success", error={"error": "E", "message": "m"})
            async with asyncio.timeout(1):
                await asyncio.gather(*manager._reseal_tasks)

        assert script.await_count == 4
        args = script.await_args.kwargs["args"]
        assert args[1].startswith("!")
        assert [json.loads(message)[0] for message in args[6:]] == ["error", "end"]
        assert not manager._reseal_tasks

    @pytest.mark.parametrize("result", [1, -1], ids=["sealed now", "already sealed"])
    async def test_confirmed_seal_needs_no_retry(self, result: int) -> None:
        manager = RedisBrokerManager()
        client = MagicMock()
        client.register_script.return_value = AsyncMock(return_value=result)
        with patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=client):
            await manager.finish("run", "success")
        assert not manager._reseal_tasks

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

        with patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=mock_client):
            events = await broker.replay(None)

        assert [event_id for event_id, _ in events] == ["evt-1", "evt-2", "evt-3"]

    @pytest.mark.asyncio
    async def test_aiter_dedups_adjacent_duplicate_live_event(self) -> None:
        """A republished (retried) live event with the same event_id is yielded once."""
        broker = self._make_broker()

        messages = [
            {"type": "subscribe", "data": 1},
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

        with patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=mock_client):
            events: list[tuple[str, object]] = []
            async for event_id, payload in broker.aiter():
                events.append((event_id, payload))

        assert [event_id for event_id, _ in events] == ["evt-1", "evt-2"]

    @pytest.mark.asyncio
    async def test_aiter_yields_events(self) -> None:
        broker = self._make_broker()

        messages = [
            {"type": "subscribe", "data": 1},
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
        mock_client.lrange = AsyncMock(return_value=[])

        with patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=mock_client):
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

        with patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=mock_client):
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

        with patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=mock_client):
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

        with patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=mock_client):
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

        with patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=mock_client):
            events = await broker.replay("evt-999")

        assert len(events) == 1
        assert events[0] == ("evt-1", ("values", {"a": 1}))

    @pytest.mark.asyncio
    async def test_replay_returns_empty_when_no_cache(self) -> None:
        broker = self._make_broker()
        mock_client = AsyncMock()
        mock_client.lrange.return_value = []

        with patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=mock_client):
            events = await broker.replay(None)

        assert events == []

    @pytest.mark.asyncio
    async def test_replay_handles_redis_failure(self) -> None:
        broker = self._make_broker()
        mock_client = AsyncMock()
        mock_client.lrange.side_effect = RedisConnectionError("Redis down")

        with patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=mock_client):
            events = await broker.replay(None)

        assert events == []

    async def test_aiter_delivers_gap_events_once_even_if_queued_on_subscription(self) -> None:
        broker = self._make_broker()
        raw = json.dumps({"event_id": "evt-1", "payload": ["values", {"a": 1}]})
        end = json.dumps({"event_id": "evt-end", "payload": ["end", {"status": "success"}]})
        client = MagicMock()
        client.lrange = AsyncMock(return_value=[raw])
        sub = AsyncMock()
        sub.get_message.side_effect = [
            {"type": "subscribe", "data": 1},
            {"type": "message", "data": raw},
            {"type": "message", "data": end},
        ]
        client.pubsub.return_value = sub

        with (
            patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=client),
            patch("aegra_api.services.redis_broker._SUBSCRIBE_ACK_TIMEOUT_SECONDS", 1.25),
        ):
            events = [event async for event in broker.aiter()]

        assert sub.get_message.await_args_list[0].kwargs == {"timeout": 1.25}
        assert events == [("evt-1", ("values", {"a": 1})), ("evt-end", ("end", {"status": "success"}))]
        assert broker.is_finished()

    @staticmethod
    def _stalled_pool(release: asyncio.Event) -> MagicMock:
        """A pool whose query outlives cancellation until *release*, then authorizes as if the cancel never came.

        psycopg waits out a server cancel with no deadline, and psycopg_pool can swallow a cancel at checkout.
        """
        authorized = MagicMock()
        authorized.fetchone = AsyncMock(return_value=(1,))

        async def execute(*_args: object) -> MagicMock:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release.wait()
            return authorized

        conn = MagicMock()
        conn.execute = execute
        pool = MagicMock()
        pool.connection.return_value.__aenter__ = AsyncMock(return_value=conn)
        pool.connection.return_value.__aexit__ = AsyncMock(return_value=False)
        return pool

    async def test_ownership_check_outliving_the_deadline_cannot_hold_the_graph_or_authorize_a_commit(self) -> None:
        manager = RedisBrokerManager()
        client = MagicMock()
        script = AsyncMock(return_value="open")
        client.register_script.return_value = script
        release = asyncio.Event()
        attempt = RunAttempt("run", "worker")

        with (
            patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=client),
            patch("aegra_api.services.redis_broker.db_manager.lg_pool", self._stalled_pool(release)),
            patch("aegra_api.services.redis_broker._PUBLICATION_TIMEOUT_SECONDS", 0.05),
        ):
            async with asyncio.timeout(1):
                await manager.publish("run", ("messages", "t"), attempt=attempt, thread_id="thread", user_id="owner")
            assert len(manager._abandoned_checks) == 1
            release.set()
            async with asyncio.timeout(1):
                while manager._abandoned_checks:
                    await asyncio.sleep(0)

        # Only the revision read ran; the late authorization committed nothing.
        assert script.await_count == 1
        assert not attempt.lost

    async def test_concurrent_checks_reserve_capacity_until_cancelled_queries_exit(self) -> None:
        client = MagicMock()
        client.register_script.return_value = AsyncMock(return_value="open")
        release = asyncio.Event()
        pool = self._stalled_pool(release)

        async def publish(run_id: str) -> None:
            await manager.publish(
                run_id, ("messages", "t"), attempt=RunAttempt(run_id, "worker"), thread_id="thread", user_id="owner"
            )

        with (
            patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=client),
            patch("aegra_api.services.redis_broker.db_manager.lg_pool", pool),
            patch("aegra_api.services.redis_broker.settings.pool.LANGGRAPH_MAX_POOL_SIZE", 8),
            patch("aegra_api.services.redis_broker._PUBLICATION_TIMEOUT_SECONDS", 0.05),
        ):
            manager = RedisBrokerManager()
            try:
                await asyncio.gather(*(publish(str(i)) for i in range(8)))
                assert pool.connection.call_count == 2
                await publish("later")
                assert pool.connection.call_count == 2
            finally:
                release.set()
                await asyncio.gather(*manager._abandoned_checks, return_exceptions=True)

    async def test_publication_deadline_bounds_blocked_completion(self, monkeypatch: pytest.MonkeyPatch) -> None:
        manager = RedisBrokerManager()
        redis = RedisManager()
        monkeypatch.setattr("aegra_api.services.redis_broker._PUBLICATION_TIMEOUT_SECONDS", 0.01)
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_URL", "redis://localhost:1/0")
        monkeypatch.setattr(Redis, "ping", AsyncMock())
        monkeypatch.setattr("aegra_api.services.redis_broker.redis_manager", redis)
        await redis.initialize()

        async def blocked(*args: object, **kwargs: object) -> None:
            await asyncio.Event().wait()

        monkeypatch.setattr(redis.get_client(), "execute_command", blocked)
        try:
            async with asyncio.timeout(1):
                await manager.finish("run", "success")
        finally:
            await manager.stop()
            await redis.close()
        assert manager.get_or_create_broker("run").is_finished()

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
    async def test_request_cancel_publishes_to_redis(self) -> None:
        """Test that request_cancel publishes cancel command to Redis"""
        manager = self._make_manager()
        mock_client = MagicMock()
        mock_client.publish = AsyncMock()

        with patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=mock_client):
            await manager.request_cancel("run-123", "cancel")

            mock_client.publish.assert_awaited_once()
            channel, message = mock_client.publish.call_args[0]
            assert channel == "aegra:run:cancel"
            payload = json.loads(message)
            assert payload == {"run_id": "run-123", "action": "cancel", "emit_end_event": False}

    @pytest.mark.asyncio
    async def test_request_cancel_falls_back_on_redis_error(self) -> None:
        """Test that request_cancel falls back to local execution on Redis error"""
        manager = self._make_manager()
        mock_client = MagicMock()
        mock_client.publish = AsyncMock(side_effect=RedisConnectionError("Redis down"))

        with (
            patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=mock_client),
            patch.object(manager, "_execute_cancel", new_callable=AsyncMock) as mock_exec,
        ):
            await manager.request_cancel("run-123", "cancel")

            mock_exec.assert_awaited_once_with("run-123", emit_end_event=True)

    @pytest.mark.parametrize("emit_end", [True, False])
    async def test_cancel_stops_attempt_without_closing_stream(self, emit_end: bool) -> None:
        manager = self._make_manager()
        task = MagicMock()
        task.done.return_value = False
        attempt = RunAttempt("run-123", "worker")
        broker = manager.get_or_create_broker(attempt.run_id)
        client = MagicMock()
        with (
            patch.dict("aegra_api.core.active_runs.active_attempts", {task: attempt}, clear=True),
            patch("aegra_api.services.redis_broker.redis_manager.get_client", return_value=client),
        ):
            await manager._execute_cancel(attempt.run_id, emit_end_event=emit_end)

        task.cancel.assert_called_once()
        assert attempt.cancelled
        assert not broker.is_finished()
        client.register_script.assert_not_called()
        client.publish.assert_not_called()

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
