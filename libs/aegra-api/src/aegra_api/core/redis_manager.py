"""Redis connection manager for the event broker."""

from contextvars import ContextVar
from inspect import signature
from typing import Any, cast
from urllib.parse import urlparse

import redis
import redis.asyncio as aioredis
import structlog
from redis import RedisError
from redis.asyncio.cluster import ClusterNode, RedisCluster
from redis.asyncio.retry import Retry
from redis.asyncio.sentinel import Sentinel
from redis.backoff import ExponentialBackoff, NoBackoff
from redis.cluster import PRIMARY
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisClusterException, ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError
from redis.typing import EncodableT

from aegra_api.settings import ClusterConfig, SentinelConfig, settings

logger = structlog.get_logger(__name__)

# RedisClusterException inherits from Exception rather than RedisError in redis-py,
# so transport/cluster error handlers across the codebase catch both.
REDIS_ERRORS: tuple[type[Exception], ...] = (RedisError, RedisClusterException)

# Older releases reissue BLPOP on their own (5.x), or drop a failed seed for good (before 7.2).
_MIN_CLUSTER_REDIS_PY: tuple[int, int] = (7, 2)
_NATIVE_ASKING = "asking" in signature(ClusterNode.execute_command).parameters
_legacy_ask_lookup: ContextVar[RedisCluster | None] = ContextVar("_legacy_ask_lookup", default=None)


def _require_cluster_capable_redis_py() -> None:
    major, minor = redis.__version__.split(".")[:2]
    if (int(major), int(minor)) < _MIN_CLUSTER_REDIS_PY:
        required = ".".join(str(part) for part in _MIN_CLUSTER_REDIS_PY)
        raise RuntimeError(f"Redis Cluster mode needs redis-py {required} or newer, found {redis.__version__}")


class _LegacyAskTarget:
    """Adapt redis-py's split ASK dispatch while reusing the target's pool."""

    def __init__(self, node: ClusterNode) -> None:
        self._node = node

    def __getattr__(self, name: str) -> Any:
        return getattr(self._node, name)

    async def execute_command(self, command: str, *args: EncodableT, **kwargs: Any) -> Any:
        if command == "ASKING":
            # Send the real ASKING when the redirected command can use the same socket.
            return True
        connection = self._node.acquire_connection()
        try:
            await self._node.disconnect_if_needed(connection)
            await connection.send_packed_command(connection.pack_command("ASKING"), False)
            await self._node.parse_response(connection, "ASKING")
            await connection.send_packed_command(connection.pack_command(command, *args), False)
            return await self._node.parse_response(connection, command, **kwargs)
        except ResponseError:
            raise
        except BaseException:
            # A cancelled or incomplete exchange may leave ASKING or an unread reply on the socket.
            await connection.disconnect(nowait=True)
            raise
        finally:
            self._node.release(connection)


class AskSafeRedisCluster(RedisCluster):
    """Follows ASK to a node that owns no slots yet, such as one just added by a scale-out.

    CLUSTER SLOTS omits such a node, so redis-py finds no entry for it and raises AttributeError.
    """

    async def initialize(self) -> RedisCluster:
        try:
            return await super().initialize()
        except (RedisConnectionError, RedisTimeoutError):
            # Older clients retry COMMAND on the same dead default primary after refreshing slots.
            primaries = self.get_primaries()
            if primaries:
                self.nodes_manager.move_node_to_end_of_cached_nodes(primaries[0].name)
            raise

    def get_node(
        self,
        host: str | None = None,
        port: int | None = None,
        node_name: str | None = None,
    ) -> ClusterNode | None:
        node = super().get_node(host, port, node_name)
        if node is None:
            if node_name:
                host, _, port_str = node_name.rpartition(":")
                port = int(port_str)
            if not host or not port:
                return None
            # Use the cluster cache so redis-py closes the target when refreshing topology.
            node = ClusterNode(host, port, PRIMARY, **self.nodes_manager.connection_kwargs)
            self.nodes_manager.set_nodes(self.nodes_manager.nodes_cache, {node.name: node})

        if node_name is not None and _legacy_ask_lookup.get() is self:
            return cast(ClusterNode, _LegacyAskTarget(node))
        return node

    async def _execute_command(self, target_node: ClusterNode, *args: EncodableT, **kwargs: Any) -> Any:
        if _NATIVE_ASKING:
            return await super()._execute_command(target_node, *args, **kwargs)

        # The legacy redirect loop looks up ASK targets by name; MOVED uses the slot map.
        token = _legacy_ask_lookup.set(self)
        try:
            return await super()._execute_command(target_node, *args, **kwargs)
        finally:
            _legacy_ask_lookup.reset(token)


class RedisManager:
    """Manages Redis connection pool lifecycle.

    Follows the same pattern as DatabaseManager: a global singleton
    initialized during app lifespan and closed on shutdown.
    """

    def __init__(self) -> None:
        self._pool: aioredis.ConnectionPool | None = None
        self._client: aioredis.Redis | RedisCluster | None = None
        self._blocking_pool: aioredis.ConnectionPool | None = None
        self._blocking_client: aioredis.Redis | RedisCluster | None = None
        self._sentinel: Sentinel | None = None

    @staticmethod
    def _connection_kwargs() -> dict[str, Any]:
        """Fresh per call so each pool gets its own Retry. Directly constructed pools default to zero
        retries; bounded retries survive disconnects and failovers. Leases dedupe RPUSH replays (#505).
        """
        return {
            "decode_responses": True,
            "health_check_interval": settings.redis.REDIS_HEALTH_CHECK_INTERVAL,
            "retry": Retry(
                ExponentialBackoff(cap=1.0, base=0.05),
                settings.redis.REDIS_RETRY_ATTEMPTS,
            ),
            "retry_on_error": [RedisConnectionError, RedisTimeoutError],
        }

    @staticmethod
    def _blocking_overrides() -> dict[str, Any]:
        """BLPOP needs a read timeout longer than its block. No retry: a reissued BLPOP would hide
        a reply lost with the old connection, so errors surface and _dequeue polls Postgres.
        """
        return {
            "socket_timeout": settings.worker.BLOCKING_SOCKET_TIMEOUT_SECONDS,
            "retry": None,
            "retry_on_timeout": False,
            "retry_on_error": [],
        }

    def _connect_direct(self) -> None:
        """Dial REDIS_URL directly."""
        self._pool = aioredis.ConnectionPool.from_url(
            settings.redis.REDIS_URL,
            max_connections=settings.redis.REDIS_MAX_CONNECTIONS,
            **self._connection_kwargs(),
        )
        self._client = aioredis.Redis(connection_pool=self._pool)

        self._blocking_pool = aioredis.ConnectionPool.from_url(
            settings.redis.REDIS_URL,
            max_connections=settings.worker.WORKER_COUNT + 2,
            decode_responses=True,
            health_check_interval=settings.redis.REDIS_HEALTH_CHECK_INTERVAL,
        )
        # Set after from_url: socket_timeout / retry_on_timeout query params in REDIS_URL override kwargs.
        self._blocking_pool.connection_kwargs.update(**self._blocking_overrides())
        self._blocking_client = aioredis.Redis(connection_pool=self._blocking_pool)

    def _connect_sentinel(self, config: SentinelConfig) -> None:
        """Sentinels and data nodes are separate servers, so they get separate credentials and kwargs.
        ``master_for`` pools re-query the sentinels per connection, so they follow a failover.
        """
        sentinel_kwargs = self._connection_kwargs()
        sentinel_kwargs["socket_connect_timeout"] = settings.redis.REDIS_SENTINEL_SOCKET_TIMEOUT
        sentinel_kwargs["socket_timeout"] = settings.redis.REDIS_SENTINEL_SOCKET_TIMEOUT
        if config.sentinel_username is not None:
            sentinel_kwargs["username"] = config.sentinel_username
        if config.sentinel_password is not None:
            sentinel_kwargs["password"] = config.sentinel_password

        # Without a read timeout, commands on a partitioned master hang until it returns instead of
        # erroring into a retry that asks the sentinels for the promoted one.
        master_kwargs = self._connection_kwargs()
        master_kwargs["socket_connect_timeout"] = settings.redis.REDIS_SENTINEL_SOCKET_TIMEOUT
        master_kwargs["socket_timeout"] = settings.redis.REDIS_SENTINEL_SOCKET_TIMEOUT
        master_kwargs["db"] = config.db
        if config.username is not None:
            master_kwargs["username"] = config.username
        if config.password is not None:
            master_kwargs["password"] = config.password

        # ssl=True wraps both hops: SSLConnection to sentinels, SentinelManagedSSLConnection to master.
        if config.ssl:
            for kwargs in (sentinel_kwargs, master_kwargs):
                kwargs["ssl"] = True
                kwargs.update(config.ssl_options)

        self._sentinel = Sentinel(
            list(config.hosts),
            sentinel_kwargs=sentinel_kwargs,
            **master_kwargs,
        )
        self._client = self._sentinel.master_for(
            config.master_name,
            max_connections=settings.redis.REDIS_MAX_CONNECTIONS,
        )
        # Tracked so close() tears the master pool down as on the direct path.
        self._pool = self._client.connection_pool

        self._blocking_client = self._sentinel.master_for(
            config.master_name,
            max_connections=settings.worker.WORKER_COUNT + 2,
            **self._blocking_overrides(),
        )
        self._blocking_pool = self._blocking_client.connection_pool

    def _connect_cluster(self, config: ClusterConfig) -> None:
        """Build RedisCluster clients for shared and blocking paths from seed endpoints."""
        _require_cluster_capable_redis_py()

        # Fixed seeds: by default redis-py swaps them for the discovered node IPs, which leaves no way
        # back once every pod has been replaced.
        common_kwargs: dict[str, Any] = {
            "dynamic_startup_nodes": False,
            "socket_connect_timeout": settings.redis.REDIS_CLUSTER_SOCKET_TIMEOUT,
        }
        if config.username is not None:
            common_kwargs["username"] = config.username
        if config.password is not None:
            common_kwargs["password"] = config.password
        if config.ssl:
            common_kwargs["ssl"] = True
            common_kwargs.update(config.ssl_options)

        shared_kwargs = self._connection_kwargs()
        shared_kwargs["max_connections"] = settings.redis.REDIS_MAX_CONNECTIONS
        shared_kwargs["socket_timeout"] = settings.redis.REDIS_CLUSTER_SOCKET_TIMEOUT
        shared_kwargs.update(common_kwargs)
        self._client = AskSafeRedisCluster(
            startup_nodes=[ClusterNode(host, port) for host, port in config.hosts],
            **shared_kwargs,
        )

        # RedisCluster falls back to 3 retries when retry=None; pass Retry(NoBackoff(), 0)
        # so a timed-out BLPOP is never reissued and _dequeue falls back to Postgres.
        blocking_kwargs: dict[str, Any] = {
            "decode_responses": True,
            "health_check_interval": settings.redis.REDIS_HEALTH_CHECK_INTERVAL,
            "max_connections": settings.worker.WORKER_COUNT + 2,
            "socket_timeout": settings.worker.BLOCKING_SOCKET_TIMEOUT_SECONDS,
            "retry": Retry(NoBackoff(), 0),
            "retry_on_error": [],
        }
        blocking_kwargs.update(common_kwargs)
        self._blocking_client = AskSafeRedisCluster(
            startup_nodes=[ClusterNode(host, port) for host, port in config.hosts],
            **blocking_kwargs,
        )

    async def initialize(self) -> None:
        """Create the connection pool and verify connectivity."""
        if self._client is not None:
            return

        sentinel_config = settings.redis.sentinel
        cluster_config = settings.redis.cluster
        if sentinel_config is not None:
            self._connect_sentinel(sentinel_config)
        elif cluster_config is not None:
            self._connect_cluster(cluster_config)
        else:
            self._connect_direct()

        await self._client.ping()  # type: ignore[invalid-await]  # redis.asyncio stubs

        # Log endpoints only, never the URL itself, which may carry credentials
        if sentinel_config is not None:
            logger.info(
                "Redis broker initialized via Sentinel",
                sentinels=[f"{host}:{port}" for host, port in sentinel_config.hosts],
                master_name=sentinel_config.master_name,
                tls=sentinel_config.ssl,
            )
        elif cluster_config is not None:
            logger.info(
                "Redis broker initialized via Cluster",
                nodes=[f"{host}:{port}" for host, port in cluster_config.hosts],
                tls=cluster_config.ssl,
            )
        else:
            parsed = urlparse(settings.redis.REDIS_URL)
            logger.info("Redis broker initialized", host=parsed.hostname, port=parsed.port)

    @staticmethod
    async def _close_client(client: aioredis.Redis | RedisCluster) -> None:
        await client.aclose()
        if isinstance(client, RedisCluster):
            # Before 8.2, aclose() leaves every connection open while a topology refresh is pending,
            # as it is after a timed-out command.
            for cache in ("nodes_cache", "startup_nodes"):
                await client.nodes_manager.aclose(cache)

    async def close(self) -> None:
        """Close Redis connection pool."""
        if self._blocking_client:
            await self._close_client(self._blocking_client)
            self._blocking_client = None
        if self._blocking_pool:
            await self._blocking_pool.disconnect()
            self._blocking_pool = None
        if self._client:
            await self._close_client(self._client)
            self._client = None
        if self._pool:
            await self._pool.disconnect()
            self._pool = None
        if self._sentinel:
            # Sentinel clients hold their own pools, separate from the master pool.
            for sentinel_client in self._sentinel.sentinels:
                await sentinel_client.aclose()
            self._sentinel = None
        logger.info("Redis broker connections closed")

    def get_client(self) -> aioredis.Redis | RedisCluster:
        """Return the shared async Redis client."""
        if self._client is None:
            raise RuntimeError("Redis not initialized. Set REDIS_BROKER_ENABLED=true and ensure Redis is running.")
        return self._client

    def get_blocking_client(self) -> aioredis.Redis | RedisCluster:
        """Return the client for blocking commands, whose read timeout outlasts the block."""
        if self._blocking_client is None:
            raise RuntimeError("Redis not initialized. Set REDIS_BROKER_ENABLED=true and ensure Redis is running.")
        return self._blocking_client


# Global Redis manager instance
redis_manager = RedisManager()
