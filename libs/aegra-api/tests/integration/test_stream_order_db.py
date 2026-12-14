"""Exercise worker publication across independent PostgreSQL and Redis connections."""

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError
from structlog.testing import capture_logs

from aegra_api.core import orm
from aegra_api.core.active_runs import RunAttempt
from aegra_api.core.database import db_manager
from aegra_api.core.redis_manager import redis_manager
from aegra_api.services.lease_reaper import LeaseReaper
from aegra_api.services.redis_broker import RedisBrokerManager
from aegra_api.services.run_completion import notify_run_completed
from aegra_api.settings import settings

pytestmark = pytest.mark.skipif(
    not os.environ.get("REDIS_URL") or not settings.redis.REDIS_BROKER_ENABLED,
    reason="Set REDIS_URL and REDIS_BROKER_ENABLED=true for stream tests",
)


@dataclass
class Stream:
    attempt: RunAttempt
    thread_id: str
    db: psycopg.AsyncConnection
    redis: Redis
    broker: RedisBrokerManager

    @property
    def channel(self) -> str:
        return f"{settings.redis.REDIS_CHANNEL_PREFIX}{self.attempt.run_id}"

    @asynccontextmanager
    async def observe(self) -> AsyncIterator[list[list[Any]]]:
        """Inspect the raw channel through unsubscribe, even past a terminal event."""
        messages: list[str] = []
        events: list[list[Any]] = []
        async with self.redis.pubsub() as raw, asyncio.timeout(6):
            await raw.subscribe(self.channel)
            assert (await raw.get_message(timeout=2))["type"] == "subscribe"
            yield events
            await raw.unsubscribe()
            async for message in raw.listen():
                if message["type"] == "unsubscribe":
                    break
                messages.append(message["data"])
        cache = f"{settings.redis.REDIS_CHANNEL_PREFIX}cache:{self.attempt.run_id}"
        assert messages == await self.redis.execute_command("LRANGE", cache, 0, -1)
        for i, raw_event in enumerate(messages, start=1):
            event = json.loads(raw_event)
            assert event["event_id"] == f"{self.attempt.run_id}_event_{i}"
            events.append(event["payload"])

    async def token(self, attempt: RunAttempt, value: str) -> None:
        await self.broker.publish(
            attempt.run_id, ("messages", value), attempt=attempt, thread_id=self.thread_id, user_id="owner"
        )

    async def revoke(self) -> None:
        await self.db.execute(
            "UPDATE runs SET status='pending', claimed_by=NULL WHERE run_id=%s", (self.attempt.run_id,)
        )


@pytest.fixture
async def stream(worker_db: psycopg.AsyncConnection) -> AsyncIterator[Stream]:
    db = worker_db
    try:
        async with asyncio.timeout(3):
            await redis_manager.initialize()
    except (RedisConnectionError, RedisTimeoutError, TimeoutError):
        await redis_manager.close()
        pytest.skip("Redis test server is unavailable")
    thread_id = str(uuid4())
    attempt = RunAttempt(str(uuid4()), "worker")
    try:
        await db_manager.initialize()
        await db.execute("INSERT INTO thread (thread_id, user_id) VALUES (%s, 'owner')", (thread_id,))
        try:
            await db.execute(
                "INSERT INTO runs (run_id, thread_id, user_id, status, claimed_by, lease_expires_at) "
                "VALUES (%s, %s, 'owner', 'running', %s, now() - interval '1 second')",
                (attempt.run_id, thread_id, attempt.claim_id),
            )
            yield Stream(attempt, thread_id, db, redis_manager.get_client(), RedisBrokerManager())
        finally:
            await db.execute("DELETE FROM thread WHERE thread_id=%s", (thread_id,))
    finally:
        await redis_manager.close()
        await db_manager.close()


async def test_each_token_needs_a_current_claim_even_before_replacement(stream: Stream) -> None:
    attempt = stream.attempt
    await stream.token(attempt, "early")
    await stream.revoke()
    await stream.token(attempt, "late")

    broker = stream.broker.get_or_create_broker(attempt.run_id)
    assert await broker.replay(None) == [(f"{attempt.run_id}_event_1", ("messages", "early"))]
    assert attempt.lost
    assert not broker.is_finished()


async def test_pool_exhaustion_skips_only_the_unverified_token(stream: Stream, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = db_manager.lg_pool
    assert pool is not None
    async with stream.observe() as events:
        await stream.token(stream.attempt, "before")
        async with AsyncExitStack() as connections:
            for _ in range(pool.max_size):
                await connections.enter_async_context(pool.connection())
            with monkeypatch.context() as patch, capture_logs() as logs:
                patch.setattr("aegra_api.services.redis_broker._PUBLICATION_TIMEOUT_SECONDS", 0.1)
                async with asyncio.timeout(2):
                    await stream.token(stream.attempt, "unverified")
            assert any(log.get("stage") == "claim_check" and log["log_level"] == "warning" for log in logs)
        assert not stream.attempt.lost
        await stream.token(stream.attempt, "after")

    assert events == [["messages", "before"], ["messages", "after"]]


async def test_remembered_revision_skips_only_the_read_and_recovers_after_expiry(
    stream: Stream, monkeypatch: pytest.MonkeyPatch
) -> None:
    execute = stream.redis.execute_command
    fetch = psycopg.AsyncCursor.fetchone
    stages: list[str] = []

    async def record_script(command: str, *args: Any, **kwargs: Any) -> Any:
        result = await execute(command, *args, **kwargs)
        if command == "EVALSHA":
            stages.append("read" if isinstance(result, str) else "append")
        return result

    async def record_check(cursor: psycopg.AsyncCursor) -> Any:
        stages.append("check")
        return await fetch(cursor)

    monkeypatch.setattr(stream.redis, "execute_command", record_script)
    monkeypatch.setattr(psycopg.AsyncCursor, "fetchone", record_check)
    async with stream.observe() as events:
        await stream.token(stream.attempt, "first")
        assert stages == ["read", "check", "append"]
        stages.clear()
        await stream.token(stream.attempt, "second")
        assert stages == ["check", "append"]
        stages.clear()
        assert await stream.redis.expire(f"{stream.channel}:revision", 0)
        await stream.token(stream.attempt, "third")
        assert stages == ["check", "append", "read", "check", "append"]
    assert events == [["messages", value] for value in ("first", "second", "third")]


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("first", ["original", "replacement", "terminal", "expired", "recreated"])
async def test_authorized_token_cannot_follow_replacement(
    stream: Stream, monkeypatch: pytest.MonkeyPatch, first: str, warm: bool
) -> None:
    original = stream.attempt
    replacement = RunAttempt(original.run_id, original.worker_name)
    checked = asyncio.Event()
    release = asyncio.Event()
    fetch = psycopg.AsyncCursor.fetchone
    # The ownership check runs in its own task, which inherits this context from the delayed publish.
    holding = ContextVar("holding", default=False)

    async def publish_held() -> None:
        holding.set(True)
        await stream.token(original, "old")

    async def hold_result(cursor: psycopg.AsyncCursor) -> Any:
        result = await fetch(cursor)
        if holding.get():
            checked.set()
            await release.wait()
        elif first == "original" and checked.is_set():
            # A wins after B read the same revision. B must recheck its claim
            # at the next revision instead of losing its first token.
            release.set()
            await delayed
        return result

    async with stream.observe() as events:
        if warm:
            await stream.token(original, "early")
        monkeypatch.setattr(psycopg.AsyncCursor, "fetchone", hold_result)
        delayed = asyncio.create_task(publish_held())
        await checked.wait()
        await stream.revoke()
        if first in ("original", "replacement"):
            await stream.db.execute(
                "UPDATE runs SET status='running', claimed_by=%s WHERE run_id=%s",
                (replacement.claim_id, replacement.run_id),
            )
            await stream.token(replacement, "new")
        elif first == "terminal":
            await stream.db.execute("UPDATE runs SET status='error' WHERE run_id=%s", (original.run_id,))
            await notify_run_completed(original.run_id, "error", error_type="TimeoutError")
        else:
            revision = f"{stream.channel}:revision"
            previous = await stream.redis.get(revision)
            assert previous and await stream.redis.expire(revision, 0)
            if first == "recreated":
                await stream.token(replacement, "unclaimed")
                current = await stream.redis.get(revision)
                assert current and current != previous
        release.set()
        await delayed

    if warm:
        early = events.pop(0)
        assert early == ["messages", "early"]
        if first == "replacement":
            assert original.lost
            assert replacement.stream_revision == await stream.redis.get(f"{stream.channel}:revision")
    if first == "terminal":
        assert events == [
            ["error", {"error": "TimeoutError", "message": "TimeoutError: execution failed"}],
            ["end", {"status": "error"}],
        ]
    elif first in ("expired", "recreated"):
        assert not events
    else:
        expected = ["old", "new"] if first == "original" else ["new"]
        assert events == [["messages", payload] for payload in expected]


async def test_graph_cannot_publish_terminal_events_while_run_is_active(stream: Stream) -> None:
    attempt = stream.attempt
    async with stream.observe() as events:
        for name in ("error", "end"):
            await stream.broker.publish(
                attempt.run_id, (name, {}), attempt=attempt, thread_id=stream.thread_id, user_id="owner"
            )
        await stream.token(attempt, "still running")
    assert events == [["messages", "still running"]]


@pytest.mark.parametrize(
    ("status", "kind"), [("success", None), ("interrupted", None), ("error", "Error"), ("error", "TimeoutError")]
)
async def test_terminal_winner_closes_empty_stream(stream: Stream, status: str, kind: str | None) -> None:
    run_id = stream.attempt.run_id
    await stream.db.execute("UPDATE runs SET status=%s, claimed_by=NULL WHERE run_id=%s", (status, run_id))
    await notify_run_completed(run_id, status, error_type=kind)
    events = await stream.broker.get_or_create_broker(run_id).replay(None)
    expected = [("end", {"status": status})]
    if kind:
        expected.insert(0, ("error", {"error": kind, "message": f"{kind}: execution failed"}))
    assert [event for _, event in events] == expected


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("reply", ["lost", "advanced", "driver_retry"])
async def test_lost_redis_reply_does_not_duplicate_an_accepted_event(
    stream: Stream, monkeypatch: pytest.MonkeyPatch, reply: str, warm: bool
) -> None:
    execute = stream.redis.execute_command
    dropped = False

    async def lose_reply(command: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal dropped
        result = await execute(command, *args, **kwargs)
        if command == "EVALSHA" and result == 1 and not dropped:
            dropped = True
            if reply != "lost":
                await stream.token(stream.attempt, "second")
            if reply == "driver_retry":
                return await execute(command, *args, **kwargs)
            raise RedisConnectionError("reply lost")
        return result

    async with stream.observe() as events:
        if warm:
            await stream.token(stream.attempt, "early")
        monkeypatch.setattr(stream.redis, "execute_command", lose_reply)
        await stream.token(stream.attempt, "first")
    assert dropped
    if warm:
        early = events.pop(0)
        assert early == ["messages", "early"]
    assert events == ([["messages", "first"], ["messages", "second"]] if reply != "lost" else [["messages", "first"]])


async def test_terminal_winner_closes_stream_even_if_revision_expires_before_append(
    stream: Stream, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = stream.attempt.run_id
    execute = stream.redis.execute_command
    expired = False

    async def expire_before_commit(command: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal expired
        if command == "EVALSHA" and not expired and any(str(arg).startswith("!") for arg in args):
            expired = await stream.redis.expire(f"{stream.channel}:revision", 0)
            await execute(command, *args, **kwargs)
            raise RedisConnectionError("terminal reply lost")
        return await execute(command, *args, **kwargs)

    async with stream.observe() as events:
        await stream.token(stream.attempt, "early")
        await stream.db.execute("UPDATE runs SET status='success', claimed_by=NULL WHERE run_id=%s", (run_id,))
        monkeypatch.setattr(stream.redis, "execute_command", expire_before_commit)
        await notify_run_completed(run_id, "success")

    assert expired
    assert events == [["messages", "early"], ["end", {"status": "success"}]]


async def test_live_subscription_catches_terminal_committed_after_replay(stream: Stream) -> None:
    run_id = stream.attempt.run_id
    reader = RedisBrokerManager().get_or_create_broker(run_id)
    assert await reader.replay(None) == []
    await stream.token(stream.attempt, "last")
    await stream.db.execute("UPDATE runs SET status='success', claimed_by=NULL WHERE run_id=%s", (run_id,))
    await notify_run_completed(run_id, "success")
    async with asyncio.timeout(3):
        assert [event async for _, event in reader.aiter()] == [("messages", "last"), ("end", {"status": "success"})]


async def test_retry_exhaustion_seals_stream_and_suppresses_revoked_worker(
    stream: Stream, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(orm, "async_session_maker", None)
    monkeypatch.setattr(settings.worker, "BG_JOB_MAX_RETRIES", 0)
    monkeypatch.setattr(settings.worker, "REAPER_INTERVAL_SECONDS", 1)
    reaper = LeaseReaper()
    run_id = stream.attempt.run_id
    async with stream.observe() as events:
        await reaper.start()
        try:
            while not await stream.redis.exists(f"{settings.redis.REDIS_CHANNEL_PREFIX}done:{run_id}"):
                await asyncio.sleep(0.02)
        finally:
            await reaper.stop()
        await stream.token(stream.attempt, "late")
    assert events == [
        ["error", {"error": "Error", "message": "Error: execution failed"}],
        ["end", {"status": "error"}],
    ]


async def test_redis_reloads_the_script_on_cold_start_and_after_cache_loss(
    stream: Stream, monkeypatch: pytest.MonkeyPatch
) -> None:
    execute = stream.redis.execute_command
    cold = True

    async def miss_once(command: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal cold
        if command == "EVALSHA" and cold:
            cold = False
            # Force a genuine NOSCRIPT response without flushing other applications' scripts.
            args = ("0" * 40, *args[1:])
        return await execute(command, *args, **kwargs)

    monkeypatch.setattr(stream.redis, "execute_command", miss_once)
    async with stream.observe() as events:
        await stream.token(stream.attempt, "early")
        assert not cold
        cold = True
        await stream.token(stream.attempt, "later")
        assert not cold
    assert events == [["messages", "early"], ["messages", "later"]]


async def test_live_only_output_and_bounded_replay_keep_their_cursors(
    stream: Stream, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("aegra_api.services.redis_broker._REPLAY_MAX_EVENTS", 2)
    run_id = stream.attempt.run_id
    for token in ("one", "two", "three"):
        await stream.token(stream.attempt, token)
    async with stream.redis.pubsub() as sub:
        await sub.subscribe(stream.channel)
        assert (await sub.get_message(timeout=2))["type"] == "subscribe"
        await stream.broker.publish(
            run_id,
            ("custom", "live"),
            attempt=stream.attempt,
            thread_id=stream.thread_id,
            user_id="owner",
            resumable=False,
        )
        assert json.loads((await sub.get_message(timeout=2))["data"]) == {
            "event_id": f"{run_id}_event_4",
            "payload": ["custom", "live"],
        }
    assert await stream.broker.get_or_create_broker(run_id).replay(None) == [
        (f"{run_id}_event_2", ("messages", "two")),
        (f"{run_id}_event_3", ("messages", "three")),
    ]
    assert await stream.broker.get_event_sequence(run_id) == 4
