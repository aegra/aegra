"""Redis connection manager for the event broker."""

from typing import Any
from urllib.parse import urlparse

import redis.asyncio as aioredis
import structlog
from redis import RedisError
from redis.asyncio.cluster import ClusterNode, RedisCluster
from redis.asyncio.retry import Retry
from redis.asyncio.sentinel import Sentinel
from redis.backoff import ExponentialBackoff, NoBackoff
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisClusterException
from redis.exceptions import TimeoutError as RedisTimeoutError

from aegra_api.settings import ClusterConfig, SentinelConfig, settings

logger = structlog.get_logger(__name__)

# RedisClusterException inherits from Exception rather than RedisError in redis-py,
# so transport/cluster error handlers across the codebase catch both.
REDIS_ERRORS: tuple[type[Exception], ...] = (RedisError, RedisClusterException)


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
        auth_tls: dict[str, Any] = {}
        if config.username is not None:
            auth_tls["username"] = config.username
        if config.password is not None:
            auth_tls["password"] = config.password
        if config.ssl:
            auth_tls["ssl"] = True
            auth_tls.update(config.ssl_options)

        shared_kwargs = self._connection_kwargs()
        shared_kwargs["max_connections"] = settings.redis.REDIS_MAX_CONNECTIONS
        shared_kwargs.update(auth_tls)
        self._client = RedisCluster(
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
        blocking_kwargs.update(auth_tls)
        self._blocking_client = RedisCluster(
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

    async def close(self) -> None:
        """Close Redis connection pool."""
        if self._blocking_client:
            await self._blocking_client.aclose()
            self._blocking_client = None
        if self._blocking_pool:
            await self._blocking_pool.disconnect()
            self._blocking_pool = None
        if self._client:
            await self._client.aclose()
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
