"""Unit tests for RedisManager"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import redis.asyncio as aioredis
from redis.asyncio.cluster import RedisCluster
from redis.asyncio.connection import SSLConnection
from redis.asyncio.retry import Retry
from redis.asyncio.sentinel import (
    MasterNotFoundError,
    Sentinel,
    SentinelConnectionPool,
    SentinelManagedConnection,
    SentinelManagedSSLConnection,
)
from redis.backoff import ExponentialBackoff
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from aegra_api.core import redis_manager as redis_manager_module
from aegra_api.core.redis_manager import AskSafeRedisCluster, RedisManager
from aegra_api.settings import RedisSettings, settings


class TestRedisManager:
    """Test RedisManager lifecycle"""

    @pytest.mark.asyncio
    async def test_initialize_creates_pool_and_pings(self) -> None:
        """Test that initialize creates connection pool and verifies connectivity"""
        manager = RedisManager()

        mock_client = AsyncMock()
        mock_pool = MagicMock()

        with (
            patch("aegra_api.core.redis_manager.aioredis.ConnectionPool") as mock_pool_cls,
            patch("aegra_api.core.redis_manager.aioredis.Redis", return_value=mock_client) as mock_redis_cls,
        ):
            mock_pool_cls.from_url.return_value = mock_pool

            await manager.initialize()

            # shared pool + dedicated pool for blocking commands
            assert mock_pool_cls.from_url.call_count == 2
            assert mock_redis_cls.call_count == 2
            mock_redis_cls.assert_called_with(connection_pool=mock_pool)
            mock_client.ping.assert_awaited_once()

        # Clean up
        manager._client = None
        manager._pool = None
        manager._blocking_client = None
        manager._blocking_pool = None

    @pytest.mark.asyncio
    async def test_blocking_pool_read_timeout_outlasts_blpop(self) -> None:
        """A BLPOP whose client read timeout fires at the end of the server-side block
        drops a job Redis already popped. The blocking pool must wait clearly longer."""
        manager = RedisManager()
        with (
            patch("aegra_api.core.redis_manager.aioredis.ConnectionPool") as mock_pool_cls,
            patch("aegra_api.core.redis_manager.aioredis.Redis", side_effect=lambda **_: AsyncMock()),
        ):
            await manager.initialize()
            shared_kwargs = mock_pool_cls.from_url.call_args_list[0].kwargs
        blocking_pool = mock_pool_cls.from_url.return_value

        assert "socket_timeout" not in shared_kwargs
        assert (
            blocking_pool.connection_kwargs.update.call_args.kwargs["socket_timeout"]
            == settings.worker.BLOCKING_SOCKET_TIMEOUT_SECONDS
        )
        assert settings.worker.BLOCKING_SOCKET_TIMEOUT_SECONDS >= settings.worker.BLPOP_TIMEOUT_SECONDS + 5
        assert manager.get_blocking_client() is not manager.get_client()

        manager._client = None
        manager._pool = None
        manager._blocking_client = None
        manager._blocking_pool = None

    @pytest.mark.asyncio
    async def test_initialize_configures_retry_and_health_checks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Pooled connections must survive server-side idle disconnects (#505).

        Non-default settings prove the values come from RedisSettings rather
        than literals. Patched through the settings object redis_manager
        holds, since a sibling test reloads aegra_api.settings.
        """
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_HEALTH_CHECK_INTERVAL", 45)
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_RETRY_ATTEMPTS", 5)
        manager = RedisManager()
        mock_client = AsyncMock()

        with (
            patch("aegra_api.core.redis_manager.aioredis.ConnectionPool") as mock_pool_cls,
            patch("aegra_api.core.redis_manager.aioredis.Redis", return_value=mock_client),
        ):
            await manager.initialize()

            kwargs = mock_pool_cls.from_url.call_args_list[0].kwargs
            assert kwargs["health_check_interval"] == 45
            retry = kwargs["retry"]
            assert isinstance(retry, Retry)
            assert retry.get_retries() == 5
            assert isinstance(retry._backoff, ExponentialBackoff)
            assert any(issubclass(RedisConnectionError, e) for e in retry._supported_errors)
            assert RedisConnectionError in kwargs["retry_on_error"]

        manager._client = None
        manager._pool = None

    @pytest.mark.asyncio
    async def test_blocking_pool_ignores_timeout_and_retry_params_in_redis_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """redis-py lets URL query params override from_url kwargs; socket_timeout=5 or
        retry_on_timeout=true in REDIS_URL must not reintroduce the BLPOP race."""
        monkeypatch.setattr(
            redis_manager_module.settings.redis,
            "REDIS_URL",
            "redis://localhost:1/0?socket_timeout=5&retry_on_timeout=true",
        )
        manager = RedisManager()
        real_from_url = aioredis.ConnectionPool.from_url
        pools: list[aioredis.ConnectionPool] = []

        def capture_from_url(url: str, **kwargs: object) -> aioredis.ConnectionPool:
            pools.append(real_from_url(url, **kwargs))
            return pools[-1]

        with (
            patch("aegra_api.core.redis_manager.aioredis.ConnectionPool.from_url", side_effect=capture_from_url),
            patch("aegra_api.core.redis_manager.aioredis.Redis", side_effect=lambda **_: AsyncMock()),
        ):
            await manager.initialize()

        shared_pool, blocking_pool = pools
        assert shared_pool.make_connection().socket_timeout == 5
        blocking_conn = blocking_pool.make_connection()
        assert blocking_conn.socket_timeout == settings.worker.BLOCKING_SOCKET_TIMEOUT_SECONDS
        # a silent BLPOP retry would discard the reply of a job the first attempt popped
        assert blocking_conn.retry.get_retries() == 0
        assert blocking_conn.retry_on_error == []

        manager._client = None
        manager._pool = None
        manager._blocking_client = None
        manager._blocking_pool = None

    @pytest.mark.asyncio
    async def test_real_pool_connections_carry_retry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """End-to-end through the real ConnectionPool: connections built from
        the pool's kwargs must have retries (asyncio default is 0)."""
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_HEALTH_CHECK_INTERVAL", 45)
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_RETRY_ATTEMPTS", 5)
        manager = RedisManager()
        mock_client = AsyncMock()
        real_from_url = aioredis.ConnectionPool.from_url
        captured: dict[str, aioredis.ConnectionPool] = {}

        def capture_from_url(url: str, **kwargs: object) -> aioredis.ConnectionPool:
            pool = real_from_url("redis://localhost:1/0", **kwargs)
            captured.setdefault("pool", pool)
            return pool

        with (
            patch(
                "aegra_api.core.redis_manager.aioredis.ConnectionPool.from_url",
                side_effect=capture_from_url,
            ),
            patch("aegra_api.core.redis_manager.aioredis.Redis", return_value=mock_client),
        ):
            await manager.initialize()

        conn = captured["pool"].make_connection()
        assert conn.retry.get_retries() == 5
        assert conn.health_check_interval == 45

        manager._client = None
        manager._pool = None

    @pytest.mark.asyncio
    async def test_initialize_is_idempotent(self) -> None:
        """Test that calling initialize twice doesn't create a second pool"""
        manager = RedisManager()
        manager._client = AsyncMock()  # Simulate already initialized

        with patch("aegra_api.core.redis_manager.aioredis.ConnectionPool") as mock_pool_cls:
            await manager.initialize()

            mock_pool_cls.from_url.assert_not_called()

        # Clean up
        manager._client = None

    @pytest.mark.asyncio
    async def test_close_cleans_up(self) -> None:
        """Test that close disposes of client and pool"""
        manager = RedisManager()
        mock_client = AsyncMock()
        mock_pool = AsyncMock()
        manager._client = mock_client
        manager._pool = mock_pool

        await manager.close()

        mock_client.aclose.assert_awaited_once()
        mock_pool.disconnect.assert_awaited_once()
        assert manager._client is None
        assert manager._pool is None

    @pytest.mark.asyncio
    async def test_close_cleans_up_blocking_pool(self) -> None:
        manager = RedisManager()
        mock_client = AsyncMock()
        mock_pool = AsyncMock()
        manager._blocking_client = mock_client
        manager._blocking_pool = mock_pool

        await manager.close()

        mock_client.aclose.assert_awaited_once()
        mock_pool.disconnect.assert_awaited_once()
        assert manager._blocking_client is None
        assert manager._blocking_pool is None

    def test_get_blocking_client_raises_when_not_initialized(self) -> None:
        with pytest.raises(RuntimeError, match="Redis not initialized"):
            RedisManager().get_blocking_client()

    @pytest.mark.asyncio
    async def test_close_when_not_initialized(self) -> None:
        """Test that close is safe when not initialized"""
        manager = RedisManager()

        # Should not raise
        await manager.close()

    def test_get_client_returns_client(self) -> None:
        """Test get_client returns the initialized client"""
        manager = RedisManager()
        mock_client = AsyncMock()
        manager._client = mock_client

        result = manager.get_client()

        assert result is mock_client

        # Clean up
        manager._client = None

    def test_get_client_raises_when_not_initialized(self) -> None:
        """Test get_client raises RuntimeError when not initialized"""
        manager = RedisManager()

        with pytest.raises(RuntimeError, match="Redis not initialized"):
            manager.get_client()


class TestRedisManagerSentinel:
    """Test the optional redis+sentinel:// connection path."""

    @staticmethod
    def _use_sentinel_url(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
        """Point the settings object redis_manager holds at a sentinel URL."""
        parsed = RedisSettings(_env_file=None, REDIS_URL=url)
        monkeypatch.setattr(redis_manager_module.settings, "redis", parsed)

    @pytest.mark.asyncio
    async def test_direct_path_is_untouched_by_default(self) -> None:
        """The default URL still goes through ConnectionPool.from_url."""
        manager = RedisManager()
        mock_client = AsyncMock()

        with (
            patch("aegra_api.core.redis_manager.aioredis.ConnectionPool") as mock_pool_cls,
            patch("aegra_api.core.redis_manager.aioredis.Redis", return_value=mock_client),
            patch("aegra_api.core.redis_manager.Sentinel") as mock_sentinel_cls,
        ):
            await manager.initialize()

            # shared pool + dedicated pool for blocking commands
            assert mock_pool_cls.from_url.call_count == 2
            mock_sentinel_cls.assert_not_called()
            assert manager._sentinel is None

        manager._client = None
        manager._pool = None

    @pytest.mark.asyncio
    async def test_sentinel_url_resolves_master(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A sentinel URL builds a Sentinel and asks it for the master."""
        self._use_sentinel_url(monkeypatch, "redis+sentinel://a.example:26379,b.example:26380/mymaster/2")
        manager = RedisManager()
        mock_client = AsyncMock()

        with (
            patch("aegra_api.core.redis_manager.aioredis.ConnectionPool") as mock_pool_cls,
            patch("aegra_api.core.redis_manager.Sentinel") as mock_sentinel_cls,
        ):
            mock_sentinel_cls.return_value.master_for.return_value = mock_client

            await manager.initialize()

            # Never dials an endpoint directly on this path
            mock_pool_cls.from_url.assert_not_called()

            hosts = mock_sentinel_cls.call_args.args[0]
            assert hosts == [("a.example", 26379), ("b.example", 26380)]
            assert mock_sentinel_cls.call_args.kwargs["db"] == 2

            # shared client + dedicated client for blocking commands, both on the same master
            master_for = mock_sentinel_cls.return_value.master_for
            assert [c.args[0] for c in master_for.call_args_list] == ["mymaster", "mymaster"]
            mock_client.ping.assert_awaited_once()
            # close() relies on the master pool being tracked like the direct one
            assert manager._pool is mock_client.connection_pool

        manager._client = None
        manager._pool = None
        manager._sentinel = None

    @pytest.mark.asyncio
    async def test_credentials_are_routed_to_the_right_servers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Data-node auth goes to the master, sentinel auth to the sentinels."""
        self._use_sentinel_url(
            monkeypatch,
            "redis+sentinel://dbuser:dbpass@a.example:26379/mymaster?sentinel_username=watcher&sentinel_password=spass",
        )
        manager = RedisManager()

        with patch("aegra_api.core.redis_manager.Sentinel") as mock_sentinel_cls:
            mock_sentinel_cls.return_value.master_for.return_value = AsyncMock()

            await manager.initialize()

            kwargs = mock_sentinel_cls.call_args.kwargs
            assert kwargs["username"] == "dbuser"
            assert kwargs["password"] == "dbpass"
            assert kwargs["sentinel_kwargs"]["username"] == "watcher"
            assert kwargs["sentinel_kwargs"]["password"] == "spass"
            # The data-node credential must not leak onto the sentinel connections
            assert kwargs["sentinel_kwargs"]["password"] != "dbpass"

        manager._client = None
        manager._pool = None
        manager._sentinel = None

    @pytest.mark.asyncio
    async def test_sentinel_path_carries_retry_and_health_checks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Both the master and the sentinel connections get the resilience settings.

        A failover is precisely when a dead connection is retried, so this path
        needs them at least as much as the direct one.
        """
        self._use_sentinel_url(monkeypatch, "redis+sentinel://a.example:26379/mymaster")
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_HEALTH_CHECK_INTERVAL", 45)
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_RETRY_ATTEMPTS", 5)
        manager = RedisManager()

        with patch("aegra_api.core.redis_manager.Sentinel") as mock_sentinel_cls:
            mock_sentinel_cls.return_value.master_for.return_value = AsyncMock()

            await manager.initialize()

            kwargs = mock_sentinel_cls.call_args.kwargs
            for scope in (kwargs, kwargs["sentinel_kwargs"]):
                assert scope["health_check_interval"] == 45
                assert isinstance(scope["retry"], Retry)
                assert scope["retry"].get_retries() == 5
                assert RedisConnectionError in scope["retry_on_error"]
            # Separate Retry instances, not one shared between the two pools
            assert kwargs["retry"] is not kwargs["sentinel_kwargs"]["retry"]

        manager._client = None
        manager._pool = None
        manager._sentinel = None

    @pytest.mark.asyncio
    async def test_real_sentinel_object_accepts_our_kwargs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Construct a genuine Sentinel, not a mock, so a bad kwarg fails here.

        No server is contacted: building the object and its master pool is
        enough to prove redis-py accepts the arguments we pass.
        """
        self._use_sentinel_url(monkeypatch, "redis+sentinel://a.example:26379,b.example:26380/mymaster/1")
        manager = RedisManager()
        config = redis_manager_module.settings.redis.sentinel
        assert config is not None

        manager._connect_sentinel(config)

        assert isinstance(manager._sentinel, Sentinel)
        assert [(s.connection_pool.connection_kwargs["host"]) for s in manager._sentinel.sentinels] == [
            "a.example",
            "b.example",
        ]
        assert manager._client is not None
        assert manager._pool is manager._client.connection_pool
        assert manager._pool.connection_kwargs["db"] == 1

        manager._client = None
        manager._pool = None
        manager._sentinel = None

    @pytest.mark.asyncio
    async def test_sentinel_blocking_client_follows_the_master_without_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """BLPOP goes through Sentinel too, with a read timeout past its block and no retry."""
        self._use_sentinel_url(monkeypatch, "redis+sentinel://a.example:26379/mymaster/1")
        manager = RedisManager()
        config = redis_manager_module.settings.redis.sentinel
        assert config is not None

        manager._connect_sentinel(config)

        blocking_pool = manager.get_blocking_client().connection_pool
        assert isinstance(blocking_pool, SentinelConnectionPool)
        assert blocking_pool is manager._blocking_pool
        assert blocking_pool is not manager._pool
        assert blocking_pool.service_name == "mymaster"
        assert blocking_pool.max_connections == settings.worker.WORKER_COUNT + 2
        blocking_conn = blocking_pool.make_connection()
        assert blocking_conn.socket_timeout == settings.worker.BLOCKING_SOCKET_TIMEOUT_SECONDS
        assert blocking_conn.retry.get_retries() == 0
        assert blocking_conn.retry_on_error == []
        assert blocking_conn.db == 1
        assert manager._pool.make_connection().retry.get_retries() == settings.redis.REDIS_RETRY_ATTEMPTS

    @pytest.mark.asyncio
    async def test_sentinel_queries_are_bounded_by_the_sentinel_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Discovery asks sentinels in turn, so each query needs a deadline."""
        self._use_sentinel_url(monkeypatch, "redis+sentinel://a.example:26379/mymaster")
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_SENTINEL_SOCKET_TIMEOUT", 2.5)
        manager = RedisManager()
        config = redis_manager_module.settings.redis.sentinel
        assert config is not None

        manager._connect_sentinel(config)

        assert manager._sentinel is not None
        sentinel_conn = manager._sentinel.sentinels[0].connection_pool.make_connection()
        assert sentinel_conn.socket_connect_timeout == 2.5
        assert sentinel_conn.socket_timeout == 2.5

    @pytest.mark.asyncio
    async def test_master_commands_are_bounded_by_the_sentinel_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A partitioned master must time out into a retry that rediscovers, not hang until it returns."""
        self._use_sentinel_url(monkeypatch, "redis+sentinel://a.example:26379/mymaster")
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_SENTINEL_SOCKET_TIMEOUT", 2.5)
        manager = RedisManager()
        config = redis_manager_module.settings.redis.sentinel
        assert config is not None

        manager._connect_sentinel(config)

        assert manager._pool is not None
        master_conn = manager._pool.make_connection()
        assert master_conn.socket_connect_timeout == 2.5
        assert master_conn.socket_timeout == 2.5
        assert RedisTimeoutError in master_conn.retry_on_error

    @pytest.mark.asyncio
    async def test_blocking_client_keeps_its_longer_read_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """BLPOP blocks past the sentinel timeout, so the master timeout must not reach its pool."""
        self._use_sentinel_url(monkeypatch, "redis+sentinel://a.example:26379/mymaster")
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_SENTINEL_SOCKET_TIMEOUT", 2.5)
        manager = RedisManager()
        config = redis_manager_module.settings.redis.sentinel
        assert config is not None

        manager._connect_sentinel(config)

        blocking_conn = manager.get_blocking_client().connection_pool.make_connection()
        assert blocking_conn.socket_timeout == settings.worker.BLOCKING_SOCKET_TIMEOUT_SECONDS

    @pytest.mark.asyncio
    async def test_an_unresponsive_sentinel_does_not_hang_discovery(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A sentinel that accepts the connection and never replies must time out, not stall startup."""
        accepted: list[asyncio.StreamWriter] = []

        async def _never_reply(_reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            accepted.append(writer)

        server = await asyncio.start_server(_never_reply, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            self._use_sentinel_url(monkeypatch, f"redis+sentinel://127.0.0.1:{port}/mymaster")
            monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_SENTINEL_SOCKET_TIMEOUT", 0.2)
            monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_RETRY_ATTEMPTS", 0)
            manager = RedisManager()
            config = redis_manager_module.settings.redis.sentinel
            assert config is not None
            manager._connect_sentinel(config)
            assert manager._sentinel is not None

            with pytest.raises(MasterNotFoundError):
                await asyncio.wait_for(manager._sentinel.discover_master("mymaster"), timeout=5)

            assert accepted, "the sentinel was never reached, so the timeout was not what ended discovery"
            await manager.close()
        finally:
            for writer in accepted:
                writer.close()
            server.close()
            await server.wait_closed()

    @pytest.mark.asyncio
    async def test_close_disposes_sentinel_clients(self) -> None:
        """The sentinel connections are pooled separately from the master's."""
        manager = RedisManager()
        manager._client = AsyncMock()
        manager._pool = AsyncMock()
        sentinel_a, sentinel_b = AsyncMock(), AsyncMock()
        manager._sentinel = MagicMock(sentinels=[sentinel_a, sentinel_b])

        await manager.close()

        sentinel_a.aclose.assert_awaited_once()
        sentinel_b.aclose.assert_awaited_once()
        assert manager._sentinel is None
        assert manager._client is None
        assert manager._pool is None


class TestRedisManagerSentinelTLS:
    """Test that rediss+sentinel:// wraps both hops in TLS.

    These build genuine redis-py objects rather than mocks: the whole point is
    that the connection classes and ssl options come out right, and a mock
    would assert nothing about that.
    """

    @staticmethod
    def _connect(monkeypatch: pytest.MonkeyPatch, url: str) -> RedisManager:
        monkeypatch.setattr(
            redis_manager_module.settings,
            "redis",
            RedisSettings(_env_file=None, REDIS_URL=url),
        )
        manager = RedisManager()
        config = redis_manager_module.settings.redis.sentinel
        assert config is not None
        manager._connect_sentinel(config)
        return manager

    def test_plaintext_sentinel_uses_no_tls_connection_classes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """redis+sentinel:// must not quietly acquire TLS."""
        manager = self._connect(monkeypatch, "redis+sentinel://a.example:26379/mymaster")

        assert manager._sentinel is not None
        assert manager._pool is not None
        assert manager._pool.connection_class is SentinelManagedConnection
        assert manager._sentinel.sentinels[0].connection_pool.connection_class is not SSLConnection

        manager._client = None
        manager._pool = None
        manager._sentinel = None

    def test_tls_applies_to_sentinels_and_master(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Both hops get TLS: the sentinels and the master they point at.

        Wrapping only the master would leave the discovery traffic -- and the
        sentinel AUTH that goes with it -- in the clear.
        """
        manager = self._connect(
            monkeypatch,
            "rediss+sentinel://a.example:26379,b.example:26379/mymaster/1?ssl_ca_certs=/certs/ca.pem",
        )

        assert manager._sentinel is not None
        assert manager._pool is not None
        for sentinel_client in manager._sentinel.sentinels:
            assert sentinel_client.connection_pool.connection_class is SSLConnection
            assert sentinel_client.connection_pool.connection_kwargs["ssl_ca_certs"] == "/certs/ca.pem"
        assert manager._pool.connection_class is SentinelManagedSSLConnection
        assert manager._pool.connection_kwargs["ssl_ca_certs"] == "/certs/ca.pem"

        manager._client = None
        manager._pool = None
        manager._sentinel = None

    def test_tls_options_reach_a_real_connection(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Build an actual connection object off the master pool.

        This is the assertion that would catch redis-py renaming or dropping
        one of the ssl_* kwargs we forward.
        """
        manager = self._connect(
            monkeypatch,
            "rediss+sentinel://a.example:26379/mymaster?ssl_ca_certs=/certs/ca.pem&ssl_check_hostname=false",
        )

        assert manager._pool is not None
        connection = manager._pool.make_connection()

        assert isinstance(connection, SentinelManagedSSLConnection)
        assert connection.ca_certs == "/certs/ca.pem"
        assert connection.check_hostname is False

        manager._client = None
        manager._pool = None
        manager._sentinel = None

    def test_hostname_verification_on_by_default_on_a_real_connection(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without ssl_check_hostname in the URL, the connection still verifies.

        redis-py's async SSLConnection defaulted check_hostname to False before
        6.0, so inheriting the default would silently weaken this on redis 5.x.
        """
        manager = self._connect(monkeypatch, "rediss+sentinel://a.example:26379/mymaster?ssl_ca_certs=/certs/ca.pem")

        assert manager._pool is not None
        connection = manager._pool.make_connection()

        assert isinstance(connection, SentinelManagedSSLConnection)
        assert connection.check_hostname is True

        manager._client = None
        manager._pool = None
        manager._sentinel = None


class TestRedisClusterManager:
    """Test RedisManager with redis+cluster:// and rediss+cluster:// URLs."""

    @staticmethod
    def _use_cluster_url(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_URL", url)

    def test_real_cluster_object_accepts_our_kwargs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Build genuine RedisCluster instances to catch any invalid redis-py kwargs."""
        self._use_cluster_url(monkeypatch, "redis+cluster://u:pw@a.example:6379,b.example:6380/0")
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_HEALTH_CHECK_INTERVAL", 45)
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_RETRY_ATTEMPTS", 5)
        monkeypatch.setattr(redis_manager_module.settings.redis, "REDIS_CLUSTER_SOCKET_TIMEOUT", 2.5)
        manager = RedisManager()
        config = redis_manager_module.settings.redis.cluster
        assert config is not None

        manager._connect_cluster(config)

        client = manager.get_client()
        blocking = manager.get_blocking_client()
        assert isinstance(client, RedisCluster)
        assert isinstance(blocking, RedisCluster)
        assert client is not blocking

        assert [(n.host, n.port) for n in client.nodes_manager.startup_nodes.values()] == [
            ("a.example", 6379),
            ("b.example", 6380),
        ]
        shared_kw = client.nodes_manager.connection_kwargs
        assert shared_kw["username"] == "u"
        assert shared_kw["password"] == "pw"
        assert shared_kw["decode_responses"] is True
        assert shared_kw["health_check_interval"] == 45
        assert shared_kw["socket_timeout"] == 2.5
        assert shared_kw["socket_connect_timeout"] == 2.5
        assert isinstance(client.retry, Retry)
        assert client.retry.get_retries() == 5

        blocking_kw = blocking.nodes_manager.connection_kwargs
        assert blocking_kw["socket_connect_timeout"] == 2.5
        assert blocking_kw["socket_timeout"] == settings.worker.BLOCKING_SOCKET_TIMEOUT_SECONDS
        assert isinstance(blocking.retry, Retry)
        assert blocking.retry.get_retries() == 0

        manager._client = None
        manager._blocking_client = None

    def test_redirect_without_a_host_registers_no_node(self) -> None:
        """Redis leaves the host out ("ASK 1234 :6379") when the target has no known endpoint."""
        client = AskSafeRedisCluster(host="a.example", port=6379)

        assert client.get_node(node_name=":6379") is None
        assert client.nodes_manager.nodes_cache == {}

    @pytest.mark.parametrize("version", ["5.0.1", "6.4.0", "7.1.1"])
    def test_redis_py_without_safe_cluster_failover_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, version: str
    ) -> None:
        self._use_cluster_url(monkeypatch, "redis+cluster://a.example:6379")
        monkeypatch.setattr(redis_manager_module.redis, "__version__", version)
        config = redis_manager_module.settings.redis.cluster
        assert config is not None

        with pytest.raises(RuntimeError, match=rf"needs redis-py 7\.2 or newer, found {version}"):
            RedisManager()._connect_cluster(config)

    @pytest.mark.parametrize("version", ["7.2.0", "8.2.1b2", "10.0.0"])
    def test_supported_redis_py_versions_are_accepted(self, monkeypatch: pytest.MonkeyPatch, version: str) -> None:
        monkeypatch.setattr(redis_manager_module.redis, "__version__", version)

        redis_manager_module._require_cluster_capable_redis_py()

    def test_old_redis_py_still_connects_outside_cluster_mode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(redis_manager_module.redis, "__version__", "5.0.1")
        manager = RedisManager()

        manager._connect_direct()

        assert manager.get_client() is not None

    def test_real_cluster_tls_options_reach_nodes_manager(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """rediss+cluster:// configures SSLConnection and forwards ssl_* kwargs."""
        self._use_cluster_url(
            monkeypatch,
            "rediss+cluster://a.example:6379?ssl_ca_certs=/certs/ca.pem&ssl_check_hostname=false",
        )
        manager = RedisManager()
        config = redis_manager_module.settings.redis.cluster
        assert config is not None

        manager._connect_cluster(config)

        client = manager.get_client()
        assert isinstance(client, RedisCluster)
        kw = client.nodes_manager.connection_kwargs
        assert kw["connection_class"] is SSLConnection
        assert kw["ssl_ca_certs"] == "/certs/ca.pem"
        assert kw["ssl_check_hostname"] is False

        manager._client = None
        manager._blocking_client = None

    def test_real_cluster_tls_hostname_verification_on_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without ssl_check_hostname in rediss+cluster://, a real node SSLConnection verifies hostnames."""
        self._use_cluster_url(monkeypatch, "rediss+cluster://a.example:6379?ssl_ca_certs=/certs/ca.pem")
        manager = RedisManager()
        config = redis_manager_module.settings.redis.cluster
        assert config is not None

        manager._connect_cluster(config)

        client = manager.get_client()
        assert isinstance(client, RedisCluster)
        node = next(iter(client.nodes_manager.startup_nodes.values()))
        assert node.connection_class is SSLConnection
        connection = node.connection_class(**node.connection_kwargs)
        assert isinstance(connection, SSLConnection)
        assert connection.ca_certs == "/certs/ca.pem"
        assert connection.check_hostname is True

        manager._client = None
        manager._blocking_client = None

    @pytest.mark.asyncio
    async def test_initialize_pings_cluster_and_close_disposes_both_clients(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """initialize() pings the cluster client and close() calls aclose() on both clients."""
        self._use_cluster_url(monkeypatch, "redis+cluster://user:secret@a.example:6379,b.example:6380")
        manager = RedisManager()
        shared_mock = MagicMock(spec=RedisCluster)
        shared_mock.ping = AsyncMock()
        shared_mock.aclose = AsyncMock()
        shared_mock.nodes_manager = MagicMock(aclose=AsyncMock())
        blocking_mock = MagicMock(spec=RedisCluster)
        blocking_mock.aclose = AsyncMock()
        blocking_mock.nodes_manager = MagicMock(aclose=AsyncMock())
        mock_logger = MagicMock()
        monkeypatch.setattr(redis_manager_module, "logger", mock_logger)

        with patch(
            "aegra_api.core.redis_manager.AskSafeRedisCluster",
            side_effect=[shared_mock, blocking_mock],
        ) as mock_cluster_cls:
            await manager.initialize()

            assert mock_cluster_cls.call_count == 2
            shared_mock.ping.assert_awaited_once()
            mock_logger.info.assert_called_once()
            assert "secret" not in str(mock_logger.info.call_args)
            assert mock_logger.info.call_args.kwargs["nodes"] == ["a.example:6379", "b.example:6380"]

            await manager.close()

            shared_mock.aclose.assert_awaited_once()
            blocking_mock.aclose.assert_awaited_once()
            assert manager._client is None
            assert manager._blocking_client is None

    @pytest.mark.asyncio
    async def test_legacy_ask_target_reraises_response_error_and_disconnects_on_io_error(self) -> None:
        from redis.exceptions import ResponseError

        from aegra_api.core.redis_manager import _LegacyAskTarget

        conn = MagicMock()
        conn.pack_command = MagicMock(side_effect=lambda *a: [a])
        conn.send_packed_command = AsyncMock()
        conn.disconnect = AsyncMock()

        node = MagicMock()
        node.acquire_connection.return_value = conn
        node.disconnect_if_needed = AsyncMock()
        node.parse_response = AsyncMock(side_effect=["OK", ResponseError("ERR boom")])
        node.release = MagicMock()

        target = _LegacyAskTarget(node)
        with pytest.raises(ResponseError, match="ERR boom"):
            await target.execute_command("GET", "k")
        conn.disconnect.assert_not_awaited()
        node.release.assert_called_once_with(conn)

        node.release.reset_mock()
        node.parse_response = AsyncMock(side_effect=RedisConnectionError("broken pipe"))
        with pytest.raises(RedisConnectionError, match="broken pipe"):
            await target.execute_command("GET", "k")
        conn.disconnect.assert_awaited_once_with(nowait=True)
        node.release.assert_called_once_with(conn)

    @pytest.mark.asyncio
    async def test_ask_safe_cluster_delegates_directly_when_native_asking_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from aegra_api.core.redis_manager import AskSafeRedisCluster

        monkeypatch.setattr(redis_manager_module, "_NATIVE_ASKING", True)
        cluster = AskSafeRedisCluster.__new__(AskSafeRedisCluster)
        node = MagicMock()
        with patch.object(RedisCluster, "_execute_command", new_callable=AsyncMock, return_value="OK") as mock_super:
            assert await cluster._execute_command(node, "PING") == "OK"
            mock_super.assert_awaited_once_with(node, "PING")
