"""In-process Redis Cluster stand-in whose nodes can be stopped, frozen, replaced or resharded.

Speaks just enough RESP2 for redis-py's cluster client, so failover tests need no Redis server.
"""

import asyncio
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from redis.crc import key_slot

HOST = "127.0.0.1"
_KEYED_COMMANDS = ("INCR", "INCRBY", "EXPIRE", "RPUSH", "LTRIM", "LRANGE", "GET", "BLPOP")


def _bulk(value: str) -> bytes:
    encoded = value.encode()
    return b"$%d\r\n%s\r\n" % (len(encoded), encoded)


def _array(items: list[bytes]) -> bytes:
    return b"*%d\r\n%s" % (len(items), b"".join(items))


def _command_table() -> bytes:
    """COMMAND reply redis-py routes by: keys at position 1, except PUBLISH, which it routes by channel."""
    rows = [(name, "write", 1) for name in _KEYED_COMMANDS] + [("PUBLISH", "pubsub", 0)]
    return _array(
        [
            _array(
                [
                    _bulk(name.lower()),
                    b":-2\r\n",
                    _array([_bulk(flag)]),
                    *[b":%d\r\n" % position] * 3,
                    *[_array([])] * 4,
                ]
            )
            for name, flag, position in rows
        ]
    )


class FakeNode:
    """One listener. A node left out of the layout still answers CLUSTER SLOTS, like a Kubernetes Service."""

    def __init__(self, cluster: "FakeRedisCluster") -> None:
        self.cluster = cluster
        self.port = 0
        self.frozen = False
        # Dies right after applying the first replay write, before the client gets a reply.
        self.dies_after_replay_write = False
        self.calls: Counter[str] = Counter()
        self._server: asyncio.Server | None = None
        self._writers: set[asyncio.StreamWriter] = set()

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._serve, HOST, self.port)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is None:
            return
        self._server.close()
        self._server = None
        for writer in list(self._writers):
            # Dropped here, not when the connection task notices, so a test never counts a dead subscriber.
            self.cluster.unsubscribe(writer)
            writer.transport.abort()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._writers.add(writer)
        asking = False
        try:
            while header := await reader.readline():
                args: list[str] = []
                for _ in range(int(header[1:])):
                    size = int((await reader.readline())[1:])
                    args.append((await reader.readexactly(size + 2))[:-2].decode())
                command = args[0].upper()
                self.calls[command] += 1
                if self.frozen:
                    continue
                reply = self._reply(command, args[1:], writer, asking=asking)
                if self.dies_after_replay_write and command in ("RPUSH", "EVAL"):
                    self.dies_after_replay_write = False
                    await self.stop()
                    return
                writer.write(reply)
                asking = command == "ASKING"
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            return
        finally:
            self._writers.discard(writer)
            self.cluster.unsubscribe(writer)
            writer.close()

    def _reply(self, command: str, args: list[str], writer: asyncio.StreamWriter, *, asking: bool) -> bytes:
        if command == "HELLO":
            return b"-ERR unknown command 'HELLO'\r\n"
        if command == "CLUSTER":
            return self.cluster.slots_reply()
        if command == "COMMAND":
            return _command_table()
        if command == "PING":
            # RESP2 answers a subscribed connection with a push-shaped pong, which redis-py matches on.
            subscribed = any(writer in writers for writers in self.cluster.subscribers.values())
            return _array([_bulk("pong"), _bulk(args[0] if args else "")]) if subscribed else b"+PONG\r\n"
        if command == "SUBSCRIBE":
            self.cluster.subscribers[args[0]].add(writer)
            return _array([_bulk("subscribe"), _bulk(args[0]), b":1\r\n"])
        if command == "PUBLISH":
            return self.cluster.publish(args[0], args[1])
        if command == "EVAL":
            return self._redirect(args[2], asking=asking) or self.cluster.append_to_replay(args[2:])
        if command in _KEYED_COMMANDS:
            return self._redirect(args[0], asking=asking) or self.cluster.execute(command, args)
        return b"+OK\r\n"

    def _redirect(self, key: str, *, asking: bool) -> bytes | None:
        slot = key_slot(key.encode())
        owner = self.cluster.owner_of(slot)
        if owner is not self:
            return None if asking else f"-MOVED {slot} {HOST}:{owner.port}\r\n".encode()
        target = self.cluster.migrating_to
        return f"-ASK {slot} {HOST}:{target.port}\r\n".encode() if target is not None else None


@dataclass
class FakeRedisCluster:
    """Nodes in ``layout`` split the slots evenly and share one dataset, as if replication were instant."""

    layout: list[FakeNode] = field(default_factory=list)
    migrating_to: FakeNode | None = None
    lists: defaultdict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    counters: Counter[str] = field(default_factory=Counter)
    expiring: set[str] = field(default_factory=set)
    subscribers: defaultdict[str, set[asyncio.StreamWriter]] = field(default_factory=lambda: defaultdict(set))
    _started: list[FakeNode] = field(default_factory=list)

    async def add_node(self) -> FakeNode:
        node = FakeNode(self)
        await node.start()
        self._started.append(node)
        return node

    async def aclose(self) -> None:
        for node in self._started:
            await node.stop()

    def open_connections(self) -> int:
        return sum(len(node._writers) for node in self._started)

    def node_serving(self, channel: str) -> FakeNode:
        """The node the only subscriber of ``channel`` is connected to."""
        (writer,) = self.subscribers[channel]
        return next(node for node in self._started if writer in node._writers)

    def _slot_ranges(self) -> list[tuple[int, int, FakeNode]]:
        size = 16384 // len(self.layout)
        last = len(self.layout) - 1
        return [
            (index * size, 16383 if index == last else (index + 1) * size - 1, node)
            for index, node in enumerate(self.layout)
        ]

    def owner_of(self, slot: int) -> FakeNode:
        return next(node for start, end, node in self._slot_ranges() if start <= slot <= end)

    def owner_of_key(self, key: str) -> FakeNode:
        return self.owner_of(key_slot(key.encode()))

    def slots_reply(self) -> bytes:
        return _array(
            [
                _array(
                    [
                        b":%d\r\n" % start,
                        b":%d\r\n" % end,
                        _array([_bulk(HOST), b":%d\r\n" % node.port, _bulk(f"node-{node.port}")]),
                    ]
                )
                for start, end, node in self._slot_ranges()
            ]
        )

    def unsubscribe(self, writer: asyncio.StreamWriter) -> None:
        for writers in self.subscribers.values():
            writers.discard(writer)

    def publish(self, channel: str, message: str) -> bytes:
        writers = self.subscribers[channel]
        for writer in writers:
            writer.write(_array([_bulk("message"), _bulk(channel), _bulk(message)]))
        return b":%d\r\n" % len(writers)

    def append_to_replay(self, args: list[str]) -> bytes:
        """Stands in for the broker's only script, applied as one step like on a real server."""
        key, _start, _ttl, *messages = args
        self.lists[key].extend(messages)
        self.expiring.add(key)
        return b"$-1\r\n"

    def execute(self, command: str, args: list[str]) -> bytes:
        key = args[0]
        if command == "EXPIRE":
            self.expiring.add(key)
        if command in ("INCR", "INCRBY"):
            self.counters[key] += int(args[1]) if command == "INCRBY" else 1
            return b":%d\r\n" % self.counters[key]
        if command == "RPUSH":
            self.lists[key].extend(args[1:])
            return b":%d\r\n" % len(self.lists[key])
        if command == "LRANGE":
            start, end = int(args[1]), int(args[2])
            return _array([_bulk(item) for item in self.lists[key][start : None if end == -1 else end + 1]])
        if command == "BLPOP":
            return _array([_bulk(key), _bulk(self.lists[key].pop(0))]) if self.lists[key] else b"*-1\r\n"
        if command == "GET":
            return _bulk(str(self.counters[key])) if key in self.counters else b"$-1\r\n"
        return b"+OK\r\n" if command == "LTRIM" else b":1\r\n"
