"""Every way out of a Redis subscription must return its pooled connection exactly once.

Real redis-py pool and sockets against an in-process server: a mocked PubSub would not
reproduce the awaits inside redis-py's own cleanup.
"""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import anyio
import pytest
import redis.asyncio as aioredis
from redis.asyncio.connection import AbstractConnection
from redis.exceptions import ConnectionError as RedisConnectionError

from aegra_api.core.redis_manager import redis_manager
from aegra_api.services.redis_broker import RedisBrokerManager, RedisRunBroker

_POOL_SIZE = 3
_CHANNEL = "aegra:run:run-1"


class FakeRedisServer:
    """Speaks enough RESP for connect, SUBSCRIBE, PUBLISH-style pushes and LRANGE."""

    def __init__(self) -> None:
        self.port = 0
        self.received: asyncio.Queue[str] = asyncio.Queue()
        self.muted_commands: set[str] = set()
        self._server: asyncio.Server | None = None
        self._writers: set[asyncio.StreamWriter] = set()
        self._subscribers: set[asyncio.StreamWriter] = set()

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
        for writer in self._writers:
            writer.close()

    async def wait_for(self, command: str) -> None:
        async with asyncio.timeout(5):
            while await self.received.get() != command:
                pass

    def push(self, event_id: str, payload: list[Any]) -> None:
        body = json.dumps({"event_id": event_id, "payload": payload})
        for writer in self._subscribers:
            writer.write(_bulk_array("message", _CHANNEL, body))

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._writers.add(writer)
        while header := await reader.readline():
            args: list[str] = []
            for _ in range(int(header[1:])):
                length = int((await reader.readline())[1:])
                args.append((await reader.readexactly(length + 2))[:-2].decode())
            self._reply(writer, args)
        self._subscribers.discard(writer)
        writer.close()

    def _reply(self, writer: asyncio.StreamWriter, args: list[str]) -> None:
        command = args[0].upper()
        if command not in self.muted_commands:
            if command == "SUBSCRIBE":
                self._subscribers.add(writer)
                writer.write(_bulk_array("subscribe", args[1])[:-2].replace(b"*2", b"*3", 1) + b"\r\n:1\r\n")
            elif command == "LRANGE":
                writer.write(b"*0\r\n")
            elif command == "HELLO":
                writer.write(b"-ERR unknown command\r\n")
            else:
                writer.write(b"+OK\r\n")
        self.received.put_nowait(command)


def _bulk_array(*items: str) -> bytes:
    parts = [f"*{len(items)}\r\n".encode()]
    parts += [f"${len(item.encode())}\r\n{item}\r\n".encode() for item in items]
    return b"".join(parts)


@pytest.fixture
async def server() -> AsyncIterator[FakeRedisServer]:
    fake = FakeRedisServer()
    await fake.start()
    yield fake
    await fake.stop()


@pytest.fixture
async def pool(server: FakeRedisServer, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[aioredis.ConnectionPool]:
    pool = aioredis.ConnectionPool(
        host="127.0.0.1", port=server.port, max_connections=_POOL_SIZE, decode_responses=True, protocol=2
    )
    monkeypatch.setattr(redis_manager, "_client", aioredis.Redis(connection_pool=pool))
    yield pool
    await pool.disconnect()


async def _assert_all_connections_returned_once(pool: aioredis.ConnectionPool) -> None:
    """A leaked slot raises MaxConnectionsError; a double release hands one connection out twice."""
    connections = [pool.get_available_connection() for _ in range(_POOL_SIZE)]
    assert len({id(connection) for connection in connections}) == _POOL_SIZE
    for connection in connections:
        await pool.release(connection)


def _run_events() -> AsyncIterator[tuple[str, Any]]:
    """One subscription attempt, below aiter()'s endless retry on a lost Redis."""
    return RedisRunBroker("run-1", _CHANNEL, "cache", "counter")._subscribe_and_listen()


def _run_events_with_retry() -> AsyncIterator[tuple[str, Any]]:
    return RedisRunBroker("run-1", _CHANNEL, "cache", "counter").aiter()


async def _read_run_stream() -> None:
    async for _ in _run_events():
        pass


async def _listen_for_cancels() -> None:
    manager = RedisBrokerManager()
    manager._running = True
    await manager._subscribe_and_handle_cancels()


subscribers = pytest.mark.parametrize("subscriber", [_read_run_stream, _listen_for_cancels])
Subscriber = Callable[[], Awaitable[None]]


async def _disconnect_client(subscriber: Subscriber, ready: Callable[[], Awaitable[None]]) -> None:
    """Cancel the way sse-starlette does: an anyio scope re-delivers it at every later await."""

    async def run() -> None:
        try:
            await subscriber()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    cancelled = asyncio.Event()
    async with asyncio.timeout(5), anyio.create_task_group() as group:
        group.start_soon(run)
        await ready()
        group.cancel_scope.cancel()
    assert cancelled.is_set()


@pytest.fixture
def stalled_subscribe(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    """Hold SUBSCRIBE after its connection has left the pool."""
    reached = asyncio.Event()
    send_command = AbstractConnection.send_command

    async def stall(self: AbstractConnection, *args: Any, **kwargs: Any) -> None:
        if args[0] == "SUBSCRIBE":
            reached.set()
            await asyncio.Event().wait()
        await send_command(self, *args, **kwargs)

    monkeypatch.setattr(AbstractConnection, "send_command", stall)
    return reached


@subscribers
async def test_returns_connection_when_cancelled_while_subscribing(
    subscriber: Subscriber, pool: aioredis.ConnectionPool, stalled_subscribe: asyncio.Event
) -> None:
    async def ready() -> None:
        await stalled_subscribe.wait()

    await _disconnect_client(subscriber, ready)

    await _assert_all_connections_returned_once(pool)


async def test_returns_connection_when_cancelled_during_end_check(
    pool: aioredis.ConnectionPool, server: FakeRedisServer
) -> None:
    server.muted_commands.add("LRANGE")

    await _disconnect_client(_read_run_stream, lambda: server.wait_for("LRANGE"))

    await _assert_all_connections_returned_once(pool)


@subscribers
async def test_returns_connection_when_cancelled_while_reading(
    subscriber: Subscriber, pool: aioredis.ConnectionPool, server: FakeRedisServer
) -> None:
    async def ready() -> None:
        await server.wait_for("SUBSCRIBE")
        await asyncio.sleep(0.1)

    await _disconnect_client(subscriber, ready)

    await _assert_all_connections_returned_once(pool)


@subscribers
async def test_returns_connection_when_cancelled_again_during_cleanup(
    subscriber: Subscriber, pool: aioredis.ConnectionPool, server: FakeRedisServer
) -> None:
    task = asyncio.ensure_future(subscriber())
    await server.wait_for("SUBSCRIBE")
    await asyncio.sleep(0.1)

    async with asyncio.timeout(5):
        while not task.done():
            task.cancel()
            await asyncio.sleep(0)

    assert task.cancelled()
    await _assert_all_connections_returned_once(pool)


@subscribers
async def test_returns_connection_when_redis_goes_away(
    subscriber: Subscriber, pool: aioredis.ConnectionPool, server: FakeRedisServer
) -> None:
    task = asyncio.ensure_future(subscriber())
    await server.wait_for("SUBSCRIBE")
    await asyncio.sleep(0.1)

    await server.stop()

    with pytest.raises(RedisConnectionError):
        await asyncio.wait_for(task, 10)
    await _assert_all_connections_returned_once(pool)


async def test_returns_connection_when_run_ends(pool: aioredis.ConnectionPool, server: FakeRedisServer) -> None:
    task = asyncio.ensure_future(_read_run_stream())
    await server.wait_for("LRANGE")
    server.push("evt-1", ["end", {"status": "success"}])

    await asyncio.wait_for(task, 5)

    await _assert_all_connections_returned_once(pool)


@pytest.mark.parametrize("stream", [_run_events, _run_events_with_retry])
async def test_returns_connection_when_generator_is_closed(
    stream: Callable[[], AsyncIterator[tuple[str, Any]]], pool: aioredis.ConnectionPool, server: FakeRedisServer
) -> None:
    events = stream()
    first = asyncio.ensure_future(anext(events))
    await server.wait_for("LRANGE")
    server.push("evt-1", ["values", {}])
    assert await asyncio.wait_for(first, 5) == ("evt-1", ("values", {}))

    await events.aclose()

    await _assert_all_connections_returned_once(pool)


async def test_stop_returns_the_cancel_listener_connection(
    pool: aioredis.ConnectionPool, server: FakeRedisServer
) -> None:
    manager = RedisBrokerManager()
    await manager.start()
    await server.wait_for("SUBSCRIBE")

    await manager.stop()

    await _assert_all_connections_returned_once(pool)
