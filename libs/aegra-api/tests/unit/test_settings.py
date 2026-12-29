"""Tests for environment-backed settings models."""

from urllib.parse import quote_plus

import pytest
from pydantic import ValidationError
from sqlalchemy.engine import make_url

from aegra_api.settings import (
    AppSettings,
    CronSettings,
    DatabaseSettings,
    RedisSettings,
    ThreadTTLSettings,
    WorkerSettings,
    _split_hosts,
)


class TestAppSettingsServerURL:
    """Test SERVER_URL derivation from HOST/PORT."""

    def _clear_app_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Remove env vars that affect AppSettings."""
        for var in (
            "HOST",
            "PORT",
            "SERVER_URL",
            "PROJECT_NAME",
            "AUTH_TYPE",
            "ENV_MODE",
            "DEBUG",
            "LOG_LEVEL",
            "LOG_VERBOSITY",
            "AEGRA_CONFIG",
            "MAX_SEARCH_LIMIT",
        ):
            monkeypatch.delenv(var, raising=False)

    def test_derives_localhost_when_host_is_all_interfaces(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """SERVER_URL uses localhost when HOST=0.0.0.0."""
        self._clear_app_env(monkeypatch)
        app = AppSettings(_env_file=None)

        assert app.HOST == "0.0.0.0"
        assert app.PORT == 2026
        assert app.SERVER_URL == "http://localhost:2026"

    def test_derives_localhost_when_host_is_loopback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """SERVER_URL uses localhost when HOST=127.0.0.1."""
        self._clear_app_env(monkeypatch)
        monkeypatch.setenv("HOST", "127.0.0.1")
        app = AppSettings(_env_file=None)

        assert app.SERVER_URL == "http://localhost:2026"

    def test_derives_with_custom_host(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """SERVER_URL uses the literal HOST when it's a custom address."""
        self._clear_app_env(monkeypatch)
        monkeypatch.setenv("HOST", "192.168.1.5")
        app = AppSettings(_env_file=None)

        assert app.SERVER_URL == "http://192.168.1.5:2026"

    def test_derives_with_custom_port(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """SERVER_URL uses the configured PORT."""
        self._clear_app_env(monkeypatch)
        monkeypatch.setenv("PORT", "9090")
        app = AppSettings(_env_file=None)

        assert app.SERVER_URL == "http://localhost:9090"

    def test_explicit_server_url_preserved(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Explicit SERVER_URL is not overridden by derivation."""
        self._clear_app_env(monkeypatch)
        monkeypatch.setenv("SERVER_URL", "https://api.example.com")
        app = AppSettings(_env_file=None)

        assert app.SERVER_URL == "https://api.example.com"

    def test_default_port_is_2026(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default PORT is 2026."""
        self._clear_app_env(monkeypatch)
        app = AppSettings(_env_file=None)

        assert app.PORT == 2026


class TestSsePingIntervalSecs:
    """``sse_ping_interval_secs`` derives an int ping value from the float setting."""

    def _clear(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("KEEPALIVE_INTERVAL_SECS", raising=False)

    def test_default_matches_default_keepalive(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clear(monkeypatch)
        app = AppSettings(_env_file=None)

        assert app.KEEPALIVE_INTERVAL_SECS == 5
        assert app.sse_ping_interval_secs == 5

    def test_truncates_floats_to_int(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """sse-starlette requires int seconds; fractional part is dropped."""
        self._clear(monkeypatch)
        monkeypatch.setenv("KEEPALIVE_INTERVAL_SECS", "10.9")
        app = AppSettings(_env_file=None)

        assert app.sse_ping_interval_secs == 10

    def test_clamps_sub_second_to_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Sub-second heartbeats (used by legacy JSON endpoints and tests)
        must not yield a zero ping interval that would flood the client."""
        self._clear(monkeypatch)
        monkeypatch.setenv("KEEPALIVE_INTERVAL_SECS", "0.5")
        app = AppSettings(_env_file=None)

        assert app.sse_ping_interval_secs == 1


class TestDatabaseURLSupport:
    """Test that DATABASE_URL is used directly for computed URLs."""

    def test_defaults_when_no_database_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Individual defaults are used when DATABASE_URL is not set."""
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.delenv("POSTGRES_USER", raising=False)
        monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
        monkeypatch.delenv("POSTGRES_HOST", raising=False)
        monkeypatch.delenv("POSTGRES_PORT", raising=False)
        monkeypatch.delenv("POSTGRES_DB", raising=False)

        db = DatabaseSettings(_env_file=None)

        assert db.POSTGRES_USER == "postgres"
        assert db.POSTGRES_HOST == "localhost"
        assert db.POSTGRES_PORT == "5432"
        assert db.POSTGRES_DB == "aegra"
        assert "postgres:postgres@localhost:5432/aegra" in db.database_url

    def test_database_url_used_directly_in_computed_urls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """DATABASE_URL is used directly with correct driver prefix."""
        monkeypatch.setenv("DATABASE_URL", "postgresql://rdsuser:rdspass@rds.aws.com:5432/prod")

        db = DatabaseSettings(_env_file=None)

        assert db.database_url == "postgresql+asyncpg://rdsuser:rdspass@rds.aws.com:5432/prod"
        assert db.database_url_sync == "postgresql://rdsuser:rdspass@rds.aws.com:5432/prod"

    def test_query_params_preserved_for_sync_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Sync URL (psycopg) preserves libpq query params verbatim — psycopg
        speaks libpq natively."""
        monkeypatch.setenv(
            "DATABASE_URL",
            "postgresql://user:pass@host:5432/db?sslmode=require&connect_timeout=10",
        )

        db = DatabaseSettings(_env_file=None)

        assert "sslmode=require" in db.database_url_sync
        assert "connect_timeout=10" in db.database_url_sync
        assert db.database_url_sync.startswith("postgresql://")

    def test_async_url_translates_sslmode_require_to_ssl_require(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """asyncpg rejects ``sslmode`` as an unknown kwarg. We rename it to
        ``ssl`` so the async engine starts cleanly when users paste a
        libpq-style URL (the common shape from RDS/Azure/GCP consoles)."""
        monkeypatch.setenv(
            "DATABASE_URL",
            "postgresql://user:pass@host:5432/db?sslmode=require",
        )

        db = DatabaseSettings(_env_file=None)

        assert "sslmode" not in db.database_url
        assert "ssl=require" in db.database_url
        assert db.database_url.startswith("postgresql+asyncpg://")

    @pytest.mark.parametrize(
        ("sslmode", "expected_ssl"),
        [
            ("disable", "disable"),
            ("allow", "prefer"),
            ("prefer", "prefer"),
            ("require", "require"),
            ("verify-ca", "verify-ca"),
            ("verify-full", "verify-full"),
        ],
    )
    def test_async_url_translates_all_sslmode_values(
        self, monkeypatch: pytest.MonkeyPatch, sslmode: str, expected_ssl: str
    ) -> None:
        monkeypatch.setenv("DATABASE_URL", f"postgresql://u:p@h:5432/db?sslmode={sslmode}")

        db = DatabaseSettings(_env_file=None)

        assert f"ssl={expected_ssl}" in db.database_url
        assert "sslmode" not in db.database_url

    @pytest.mark.parametrize("sslmode", ["disable", "allow", "prefer", "require", "verify-ca", "verify-full"])
    def test_translated_ssl_value_is_accepted_by_asyncpg(self, monkeypatch: pytest.MonkeyPatch, sslmode: str) -> None:
        """The emitted ``ssl`` value must parse via asyncpg's SSLMode — the
        previous ``true``/``false`` spellings raised ClientConfigurationError
        at engine startup (GH #404)."""
        from urllib.parse import parse_qs, urlsplit

        # SSLMode lives in a private asyncpg module; skip loudly (not silently)
        # if a future asyncpg moves it, rather than masking a real regression.
        connect_utils = pytest.importorskip("asyncpg.connect_utils")
        ssl_mode = getattr(connect_utils, "SSLMode", None)
        if ssl_mode is None:
            pytest.skip("asyncpg.connect_utils.SSLMode not found in this asyncpg version")

        monkeypatch.setenv("DATABASE_URL", f"postgresql://u:p@h:5432/db?sslmode={sslmode}")
        db = DatabaseSettings(_env_file=None)

        ssl_value = parse_qs(urlsplit(db.database_url).query)["ssl"][0]
        ssl_mode.parse(ssl_value)  # raises if asyncpg would reject it

    def test_async_url_strips_other_libpq_only_params(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``channel_binding`` / ``sslcert`` etc. also crash asyncpg as unknown
        kwargs. Strip them from the async URL; users needing them must set
        PG* env vars instead (psycopg sync path still sees the libpq form)."""
        monkeypatch.setenv(
            "DATABASE_URL",
            "postgresql://u:p@h:5432/db?channel_binding=require&sslcert=/x.pem&connect_timeout=10",
        )

        db = DatabaseSettings(_env_file=None)

        assert "channel_binding" not in db.database_url
        assert "sslcert" not in db.database_url
        # Non-libpq-only params are preserved.
        assert "connect_timeout=10" in db.database_url

    def test_async_url_unknown_sslmode_is_dropped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Unknown sslmode values are dropped (with a warning) rather than
        forwarded to asyncpg, which would crash on the unknown kwarg."""
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h:5432/db?sslmode=bogus")

        db = DatabaseSettings(_env_file=None)

        assert "sslmode" not in db.database_url
        assert "ssl=" not in db.database_url

    def test_async_url_no_query_params_untouched(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h:5432/db")

        db = DatabaseSettings(_env_file=None)

        assert "?" not in db.database_url
        assert db.database_url.endswith("/db")

    def test_driver_prefix_normalized(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Driver prefix is always normalized regardless of input."""
        monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://user:pass@host:5432/db")

        db = DatabaseSettings(_env_file=None)

        assert db.database_url.startswith("postgresql+asyncpg://")
        assert db.database_url_sync.startswith("postgresql://")
        assert not db.database_url_sync.startswith("postgresql+")

    def test_legacy_postgres_scheme_normalized(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Legacy postgres:// scheme (Heroku/Render) is normalized."""
        monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@host:5432/db")

        db = DatabaseSettings(_env_file=None)

        assert db.database_url.startswith("postgresql+asyncpg://")
        assert db.database_url_sync.startswith("postgresql://")
        assert "user:pass@host:5432/db" in db.database_url

    def test_individual_vars_still_work(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Individual POSTGRES_* vars work when DATABASE_URL is not set."""
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.setenv("POSTGRES_USER", "custom_user")
        monkeypatch.setenv("POSTGRES_PASSWORD", "custom_pass")
        monkeypatch.setenv("POSTGRES_HOST", "custom-host")
        monkeypatch.setenv("POSTGRES_PORT", "5555")
        monkeypatch.setenv("POSTGRES_DB", "custom_db")

        db = DatabaseSettings(_env_file=None)

        assert db.POSTGRES_USER == "custom_user"
        assert "custom_user:custom_pass@custom-host:5555/custom_db" in db.database_url

    def test_malformed_database_url_does_not_crash(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Malformed DATABASE_URL doesn't crash — regex just won't match."""
        monkeypatch.setenv("DATABASE_URL", "not-a-url")

        db = DatabaseSettings(_env_file=None)

        # _normalize_scheme won't match, so URL passes through as-is
        assert db.DATABASE_URL == "not-a-url"


class TestSpecialCharactersInCredentials:
    """Test that special characters in POSTGRES_USER/POSTGRES_PASSWORD are URL-encoded."""

    def _clear_db_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for var in (
            "DATABASE_URL",
            "POSTGRES_USER",
            "POSTGRES_PASSWORD",
            "POSTGRES_HOST",
            "POSTGRES_PORT",
            "POSTGRES_DB",
        ):
            monkeypatch.delenv(var, raising=False)

    @pytest.mark.parametrize(
        ("password", "expected_encoded"),
        [
            pytest.param("p@ssword", quote_plus("p@ssword"), id="at_sign"),
            pytest.param("p/ss#word", quote_plus("p/ss#word"), id="slash_and_hash"),
            pytest.param("pass%word", quote_plus("pass%word"), id="percent"),
            pytest.param("p?ss=word", quote_plus("p?ss=word"), id="question_and_equals"),
            pytest.param("p:ss+word", quote_plus("p:ss+word"), id="colon_and_plus"),
            pytest.param("p@ss/w#rd%2B", quote_plus("p@ss/w#rd%2B"), id="multiple_special"),
        ],
    )
    def test_password_url_encoded_in_database_url(
        self, monkeypatch: pytest.MonkeyPatch, password: str, expected_encoded: str
    ) -> None:
        """Special characters in POSTGRES_PASSWORD are URL-encoded in database_url."""
        self._clear_db_env(monkeypatch)
        monkeypatch.setenv("POSTGRES_USER", "user")
        monkeypatch.setenv("POSTGRES_PASSWORD", password)

        db = DatabaseSettings(_env_file=None)

        assert f"user:{expected_encoded}@" in db.database_url
        assert db.database_url.startswith("postgresql+asyncpg://")

    @pytest.mark.parametrize(
        ("password", "expected_encoded"),
        [
            pytest.param("p@ssword", quote_plus("p@ssword"), id="at_sign"),
            pytest.param("p/ss#word", quote_plus("p/ss#word"), id="slash_and_hash"),
        ],
    )
    def test_password_url_encoded_in_database_url_sync(
        self, monkeypatch: pytest.MonkeyPatch, password: str, expected_encoded: str
    ) -> None:
        """Special characters in POSTGRES_PASSWORD are URL-encoded in database_url_sync."""
        self._clear_db_env(monkeypatch)
        monkeypatch.setenv("POSTGRES_USER", "user")
        monkeypatch.setenv("POSTGRES_PASSWORD", password)

        db = DatabaseSettings(_env_file=None)

        assert f"user:{expected_encoded}@" in db.database_url_sync
        assert db.database_url_sync.startswith("postgresql://")

    def test_user_with_special_chars_url_encoded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Special characters in POSTGRES_USER are URL-encoded."""
        self._clear_db_env(monkeypatch)
        monkeypatch.setenv("POSTGRES_USER", "user@domain")
        monkeypatch.setenv("POSTGRES_PASSWORD", "pass")

        db = DatabaseSettings(_env_file=None)

        expected_user = quote_plus("user@domain")
        assert f"{expected_user}:pass@" in db.database_url
        assert f"{expected_user}:pass@" in db.database_url_sync

    def test_both_user_and_password_with_special_chars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Both POSTGRES_USER and POSTGRES_PASSWORD with special chars are encoded."""
        self._clear_db_env(monkeypatch)
        monkeypatch.setenv("POSTGRES_USER", "u@er")
        monkeypatch.setenv("POSTGRES_PASSWORD", "p@ss/word")

        db = DatabaseSettings(_env_file=None)

        expected_user = quote_plus("u@er")
        expected_pass = quote_plus("p@ss/word")
        assert f"{expected_user}:{expected_pass}@" in db.database_url
        assert f"{expected_user}:{expected_pass}@" in db.database_url_sync

    def test_plain_credentials_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Credentials without special characters produce the same URL as before."""
        self._clear_db_env(monkeypatch)
        monkeypatch.setenv("POSTGRES_USER", "admin")
        monkeypatch.setenv("POSTGRES_PASSWORD", "secret123")

        db = DatabaseSettings(_env_file=None)

        assert "admin:secret123@" in db.database_url
        assert "admin:secret123@" in db.database_url_sync


class TestMultiHostDatabaseURL:
    """Test multi-host DATABASE_URL support for native PostgreSQL HA."""

    def test_multihost_converted_for_asyncpg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Multi-host libpq URL is converted to SQLAlchemy query-param format for asyncpg."""
        monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@h1:5432,h2:5433/db")

        db = DatabaseSettings(_env_file=None)

        assert db.database_url == "postgresql+asyncpg://user:pass@/db?host=h1,h2&port=5432,5433"

    def test_multihost_preserved_for_psycopg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Multi-host URL is kept in libpq format for psycopg (database_url_sync)."""
        monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@h1:5432,h2:5433/db")

        db = DatabaseSettings(_env_file=None)

        assert db.database_url_sync == "postgresql://user:pass@h1:5432,h2:5433/db"

    def test_multihost_preserves_query_params(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Multi-host conversion plays nicely with the libpq → asyncpg
        translation layer: hosts/ports preserved verbatim, ``sslmode`` rewritten
        to ``ssl``, and libpq-only kwargs (``target_session_attrs``) stripped
        because asyncpg rejects them."""
        monkeypatch.setenv(
            "DATABASE_URL",
            "postgresql://user:pass@h1:5432,h2:5432/db?target_session_attrs=read-write&sslmode=require",
        )

        db = DatabaseSettings(_env_file=None)

        url = db.database_url
        assert url.startswith("postgresql+asyncpg://user:pass@/db?")
        assert "host=h1,h2" in url
        assert "port=5432,5432" in url
        assert "ssl=require" in url
        # libpq-only kwargs that asyncpg would reject are stripped.
        assert "target_session_attrs" not in url
        assert "sslmode" not in url
        # Sync (psycopg) URL keeps the libpq spelling — psycopg accepts it.
        assert "target_session_attrs=read-write" in db.database_url_sync
        assert "sslmode=require" in db.database_url_sync

    @pytest.mark.parametrize(
        ("env_url", "expected_hosts", "expected_ports"),
        [
            pytest.param(
                "postgresql://user:pass@h1,h2/db",
                "host=h1,h2",
                "port=5432,5432",
                id="defaults_port_when_omitted",
            ),
            pytest.param(
                "postgresql://user:pass@h1:5432,h2/db",
                "host=h1,h2",
                "port=5432,5432",
                id="mixed_ports",
            ),
            pytest.param(
                "postgresql://u:p@h1:5432,h2:5432,h3:5432/db",
                "host=h1,h2,h3",
                "port=5432,5432,5432",
                id="three_hosts",
            ),
            pytest.param(
                "postgresql://u:p@h1:,h2:5433/db",
                "host=h1,h2",
                "port=5432,5433",
                id="trailing_colon_defaults_port",
            ),
            pytest.param(
                "postgresql://u:p@[::1]:5432,[::2]:5433/db",
                "host=[::1],[::2]",
                "port=5432,5433",
                id="ipv6_hosts",
            ),
            pytest.param(
                "postgresql://u:p@[::1],[::2]/db",
                "host=[::1],[::2]",
                "port=5432,5432",
                id="ipv6_without_port",
            ),
        ],
    )
    def test_multihost_host_port_matrix(
        self,
        monkeypatch: pytest.MonkeyPatch,
        env_url: str,
        expected_hosts: str,
        expected_ports: str,
    ) -> None:
        """Multi-host URLs are parsed into correct host/port query params."""
        monkeypatch.setenv("DATABASE_URL", env_url)

        db = DatabaseSettings(_env_file=None)

        assert expected_hosts in db.database_url
        assert expected_ports in db.database_url

    def test_malformed_ipv6_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Malformed bracketed IPv6 (missing closing bracket) raises at startup."""
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@[::1:5432,[::2]:5433/db")

        db = DatabaseSettings(_env_file=None)

        with pytest.raises(ValueError, match="missing closing bracket"):
            _ = db.database_url

    def test_non_integer_port_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Non-integer port in multi-host URL raises at startup."""
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h1:abc,h2:5433/db")

        db = DatabaseSettings(_env_file=None)

        with pytest.raises(ValueError, match="Non-integer port"):
            _ = db.database_url

    def test_single_host_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Single-host URL is not rewritten."""
        monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@h1:5432/db")

        db = DatabaseSettings(_env_file=None)

        assert db.database_url == "postgresql+asyncpg://user:pass@h1:5432/db"

    def test_multihost_no_userinfo(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Multi-host URL without userinfo is converted correctly."""
        monkeypatch.setenv("DATABASE_URL", "postgresql://h1:5432,h2:5432/db")

        db = DatabaseSettings(_env_file=None)

        assert db.database_url == "postgresql+asyncpg:///db?host=h1,h2&port=5432,5432"

    def test_multihost_rewritten_url_parses_with_sqlalchemy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Asyncpg multi-host URL must parse via SQLAlchemy (alembic env path).

        ``target_session_attrs`` is libpq-only and stripped from the async URL
        (asyncpg would reject it as an unknown kwarg). The sync URL retains it.
        """
        monkeypatch.setenv(
            "DATABASE_URL",
            "postgresql://user:pass@h1:5432,h2:5432/db?target_session_attrs=read-write",
        )

        db = DatabaseSettings(_env_file=None)
        url = make_url(db.database_url)

        assert url.drivername == "postgresql+asyncpg"
        assert url.database == "db"
        # Multi-host details live in query params, not in url.host.
        assert url.query["host"] == "h1,h2"
        assert url.query["port"] == "5432,5432"
        assert "target_session_attrs" not in url.query

    def test_database_url_sync_preserves_libpq_multihost(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """database_url_sync must preserve libpq comma-host syntax (psycopg consumers)."""
        monkeypatch.setenv(
            "DATABASE_URL",
            "postgresql://user:pass@h1:5432,h2:5432/db?target_session_attrs=read-write",
        )

        db = DatabaseSettings(_env_file=None)

        # Raw libpq form: comma-separated hosts in the authority, no
        # ``host=`` query param rewrite, no async driver suffix.
        assert "h1:5432,h2:5432" in db.database_url_sync
        assert "host=" not in db.database_url_sync
        assert db.database_url_sync.startswith("postgresql://")


class TestRedisSettingsValidation:
    """Test that Redis resilience settings cannot enable unbounded retries."""

    @pytest.mark.parametrize(
        "setting_name",
        ("REDIS_HEALTH_CHECK_INTERVAL", "REDIS_RETRY_ATTEMPTS"),
    )
    def test_rejects_negative_values(self, monkeypatch: pytest.MonkeyPatch, setting_name: str) -> None:
        monkeypatch.setenv(setting_name, "-1")

        with pytest.raises(ValidationError, match=setting_name):
            RedisSettings(_env_file=None)

    def test_accepts_zero_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("REDIS_HEALTH_CHECK_INTERVAL", "0")
        monkeypatch.setenv("REDIS_RETRY_ATTEMPTS", "0")

        redis = RedisSettings(_env_file=None)

        assert redis.REDIS_HEALTH_CHECK_INTERVAL == 0
        assert redis.REDIS_RETRY_ATTEMPTS == 0

    def test_cluster_socket_timeout_defaults_to_a_bound(self) -> None:
        assert RedisSettings(_env_file=None).REDIS_CLUSTER_SOCKET_TIMEOUT == 5.0

    @pytest.mark.parametrize("value", ["0", "-1"])
    def test_cluster_socket_timeout_must_be_positive(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        monkeypatch.setenv("REDIS_CLUSTER_SOCKET_TIMEOUT", value)

        with pytest.raises(ValidationError, match="REDIS_CLUSTER_SOCKET_TIMEOUT"):
            RedisSettings(_env_file=None)

    def test_sentinel_socket_timeout_defaults_to_a_bound(self) -> None:
        assert RedisSettings(_env_file=None).REDIS_SENTINEL_SOCKET_TIMEOUT == 5.0

    @pytest.mark.parametrize("value", ["0", "-1"])
    def test_sentinel_socket_timeout_must_be_positive(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        """0 would not mean "no timeout" to redis-py, and no timeout is what this setting exists to prevent."""
        monkeypatch.setenv("REDIS_SENTINEL_SOCKET_TIMEOUT", value)

        with pytest.raises(ValidationError, match="REDIS_SENTINEL_SOCKET_TIMEOUT"):
            RedisSettings(_env_file=None)


class TestWorkerSettingsLeaseValidation:
    """Test that lease timing invariants are enforced at startup."""

    def _clear_worker_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for var in (
            "LEASE_DURATION_SECONDS",
            "HEARTBEAT_INTERVAL_SECONDS",
            "REAPER_INTERVAL_SECONDS",
            "WORKER_COUNT",
            "N_JOBS_PER_WORKER",
            "WORKER_QUEUE_KEY",
            "WORKER_DRAIN_TIMEOUT",
            "BG_JOB_TIMEOUT_SECS",
            "BG_JOB_MAX_RETRIES",
            "POSTGRES_POLL_INTERVAL_SECONDS",
            "BLPOP_TIMEOUT_SECONDS",
            "BLOCKING_SOCKET_TIMEOUT_SECONDS",
        ):
            monkeypatch.delenv(var, raising=False)

    def test_defaults_pass_validation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clear_worker_env(monkeypatch)
        ws = WorkerSettings(_env_file=None)
        assert ws.LEASE_DURATION_SECONDS == 30
        assert ws.HEARTBEAT_INTERVAL_SECONDS == 10

    def test_rejects_lease_equal_to_two_heartbeats(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clear_worker_env(monkeypatch)
        monkeypatch.setenv("LEASE_DURATION_SECONDS", "20")
        monkeypatch.setenv("HEARTBEAT_INTERVAL_SECONDS", "10")
        with pytest.raises(ValueError, match="LEASE_DURATION_SECONDS.*must be greater"):
            WorkerSettings(_env_file=None)

    def test_rejects_lease_less_than_two_heartbeats(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clear_worker_env(monkeypatch)
        monkeypatch.setenv("LEASE_DURATION_SECONDS", "10")
        monkeypatch.setenv("HEARTBEAT_INTERVAL_SECONDS", "10")
        with pytest.raises(ValueError, match="LEASE_DURATION_SECONDS.*must be greater"):
            WorkerSettings(_env_file=None)

    def test_accepts_lease_greater_than_two_heartbeats(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clear_worker_env(monkeypatch)
        monkeypatch.setenv("LEASE_DURATION_SECONDS", "21")
        monkeypatch.setenv("HEARTBEAT_INTERVAL_SECONDS", "10")
        ws = WorkerSettings(_env_file=None)
        assert ws.LEASE_DURATION_SECONDS == 21

    def test_rejects_blocking_socket_timeout_not_outlasting_blpop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Read timeout == BLPOP block is the race that loses popped jobs."""
        self._clear_worker_env(monkeypatch)
        monkeypatch.setenv("BLPOP_TIMEOUT_SECONDS", "5")
        monkeypatch.setenv("BLOCKING_SOCKET_TIMEOUT_SECONDS", "5")
        with pytest.raises(ValueError, match="BLOCKING_SOCKET_TIMEOUT_SECONDS.*must exceed"):
            WorkerSettings(_env_file=None)

    @pytest.mark.parametrize("value", ["0", "-1"])
    def test_rejects_non_positive_blpop_timeout(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        """BLPOP with timeout 0 blocks forever, so no finite read timeout can outlast it."""
        self._clear_worker_env(monkeypatch)
        monkeypatch.setenv("BLPOP_TIMEOUT_SECONDS", value)
        with pytest.raises(ValueError, match="BLPOP_TIMEOUT_SECONDS"):
            WorkerSettings(_env_file=None)

    def test_default_blocking_socket_timeout_outlasts_blpop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clear_worker_env(monkeypatch)
        ws = WorkerSettings(_env_file=None)
        assert ws.BLOCKING_SOCKET_TIMEOUT_SECONDS >= ws.BLPOP_TIMEOUT_SECONDS + 5


class TestCronSettingsValidation:
    """Test that cron scheduler timing is validated at startup."""

    def _clear_cron_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for var in ("CRON_ENABLED", "CRON_POLL_INTERVAL_SECONDS"):
            monkeypatch.delenv(var, raising=False)

    def test_defaults_pass_validation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clear_cron_env(monkeypatch)
        cron = CronSettings(_env_file=None)
        assert cron.CRON_POLL_INTERVAL_SECONDS == 60

    def test_rejects_non_positive_poll_interval(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clear_cron_env(monkeypatch)
        monkeypatch.setenv("CRON_POLL_INTERVAL_SECONDS", "0")

        with pytest.raises((ValueError, ValidationError), match="CRON_POLL_INTERVAL_SECONDS"):
            CronSettings(_env_file=None)


class TestThreadTTLSettings:
    """AEGRA_THREAD_TTL is passed through raw; parsing lives in services.thread_ttl."""

    def test_defaults_to_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("AEGRA_THREAD_TTL", raising=False)
        monkeypatch.delenv("LANGGRAPH_THREAD_TTL", raising=False)
        ttl = ThreadTTLSettings(_env_file=None)

        assert ttl.AEGRA_THREAD_TTL is None
        assert ttl.LANGGRAPH_THREAD_TTL is None

    def test_raw_string_passthrough(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AEGRA_THREAD_TTL", '{"default_ttl": 60}')
        ttl = ThreadTTLSettings(_env_file=None)

        assert ttl.AEGRA_THREAD_TTL == '{"default_ttl": 60}'


class TestMaxSearchLimit:
    """MAX_SEARCH_LIMIT defaults to the LangGraph Platform threads.search max."""

    def test_default_matches_langgraph_threads_search_max(
        self: "TestMaxSearchLimit", monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("MAX_SEARCH_LIMIT", raising=False)
        app = AppSettings(_env_file=None)
        assert app.MAX_SEARCH_LIMIT == 1000

    def test_reads_from_environment(self: "TestMaxSearchLimit", monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MAX_SEARCH_LIMIT", "500")
        app = AppSettings(_env_file=None)
        assert app.MAX_SEARCH_LIMIT == 500

    def test_rejects_zero(self: "TestMaxSearchLimit", monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MAX_SEARCH_LIMIT", "0")
        with pytest.raises(ValidationError):
            AppSettings(_env_file=None)

    def test_rejects_negative(self: "TestMaxSearchLimit", monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MAX_SEARCH_LIMIT", "-1")
        with pytest.raises(ValidationError):
            AppSettings(_env_file=None)


class TestRedisSentinelURL:
    """Test the optional redis+sentinel:// scheme on REDIS_URL."""

    @pytest.mark.parametrize("url", ["redis://localhost:6379/0", "rediss://cache.example.com:6380/1"])
    def test_direct_urls_have_no_sentinel_config(self, monkeypatch: pytest.MonkeyPatch, url: str) -> None:
        """A non-sentinel scheme leaves the direct path completely untouched."""
        monkeypatch.setenv("REDIS_URL", url)

        assert RedisSettings(_env_file=None).sentinel is None

    def test_default_url_has_no_sentinel_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Sentinel is opt-in: the default REDIS_URL does not enable it."""
        monkeypatch.delenv("REDIS_URL", raising=False)

        assert RedisSettings(_env_file=None).sentinel is None

    def test_parses_hosts_and_master_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Comma-separated endpoints and the master name come off the URL."""
        monkeypatch.setenv("REDIS_URL", "redis+sentinel://a.example:26379,b.example:26380/mymaster")

        sentinel = RedisSettings(_env_file=None).sentinel

        assert sentinel is not None
        assert sentinel.hosts == (("a.example", 26379), ("b.example", 26380))
        assert sentinel.master_name == "mymaster"
        assert sentinel.db == 0

    def test_host_without_port_defaults_to_26379(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A bare host takes the standard sentinel port."""
        monkeypatch.setenv("REDIS_URL", "redis+sentinel://a.example,b.example:26380/mymaster")

        sentinel = RedisSettings(_env_file=None).sentinel

        assert sentinel is not None
        assert sentinel.hosts == (("a.example", 26379), ("b.example", 26380))

    def test_parses_database_index(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The second path segment is the database index."""
        monkeypatch.setenv("REDIS_URL", "redis+sentinel://a.example:26379/mymaster/3")

        sentinel = RedisSettings(_env_file=None).sentinel

        assert sentinel is not None
        assert sentinel.db == 3

    def test_parses_bracketed_ipv6(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """IPv6 literals need brackets to disambiguate the port separator."""
        monkeypatch.setenv("REDIS_URL", "redis+sentinel://[::1]:26379,[fd00::2]/mymaster")

        sentinel = RedisSettings(_env_file=None).sentinel

        assert sentinel is not None
        assert sentinel.hosts == (("::1", 26379), ("fd00::2", 26379))

    def test_userinfo_is_the_data_node_credential(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Userinfo means what it means in a plain redis:// URL, and is decoded."""
        password = quote_plus("p@ss:word")
        monkeypatch.setenv("REDIS_URL", f"redis+sentinel://someuser:{password}@a.example:26379/mymaster")

        sentinel = RedisSettings(_env_file=None).sentinel

        assert sentinel is not None
        assert sentinel.username == "someuser"
        assert sentinel.password == "p@ss:word"
        assert sentinel.sentinel_username is None
        assert sentinel.sentinel_password is None

    def test_password_only_userinfo(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The common `:password@` form leaves the username unset."""
        monkeypatch.setenv("REDIS_URL", "redis+sentinel://:secret@a.example:26379/mymaster")

        sentinel = RedisSettings(_env_file=None).sentinel

        assert sentinel is not None
        assert sentinel.username is None
        assert sentinel.password == "secret"

    def test_sentinel_credentials_come_from_query_params(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Sentinels usually have their own AUTH, distinct from the data nodes'."""
        monkeypatch.setenv(
            "REDIS_URL",
            "redis+sentinel://:datapass@a.example:26379/mymaster?sentinel_username=watcher&sentinel_password=spass",
        )

        sentinel = RedisSettings(_env_file=None).sentinel

        assert sentinel is not None
        assert sentinel.password == "datapass"
        assert sentinel.sentinel_username == "watcher"
        assert sentinel.sentinel_password == "spass"

    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("redis+sentinel://a.example:26379", "missing the master name"),
            ("redis+sentinel://a.example:26379/", "missing the master name"),
            ("redis+sentinel://a.example:abc/mymaster", "Non-integer port"),
            ("redis+sentinel://a.example:65536/mymaster", "Port out of range"),
            ("redis+sentinel://a.example:0/mymaster", "Port out of range"),
            ("redis+sentinel://a.example:26379/mymaster/xyz", "Non-integer database index"),
            ("redis+sentinel://a.example:26379/mymaster/0/extra", "too many path segments"),
            ("redis+sentinel:///mymaster", "no sentinel endpoints"),
            ("redis+sentinel://[::1:26379/mymaster", "REDIS_URL is not a valid URL"),
            ("redis+sentinel://a.example:26379/mymaster?db=2", "Unsupported query parameters"),
            ("rediss+sentinel://a.example:26379/mymaster?ssl_cert_reqs=bogus", "ssl_cert_reqs must be one of"),
            ("rediss+sentinel://a.example:26379/mymaster?ssl_check_hostname=maybe", "must be a boolean"),
            ("redis+sentinel://a.example:26379/mymaster?ssl_ca_certs=/ca.pem", "need the rediss\\+sentinel:// scheme"),
        ],
    )
    def test_malformed_urls_fail_at_startup(self, monkeypatch: pytest.MonkeyPatch, url: str, expected: str) -> None:
        """A typo raises when settings are built, not at the first connection."""
        monkeypatch.setenv("REDIS_URL", url)

        with pytest.raises(ValidationError, match=expected):
            RedisSettings(_env_file=None)

    @pytest.mark.parametrize(
        "url",
        [
            "redis+sentinel://user:dbsecret@a.example:26379/mymaster/xyz?sentinel_password=sentsecret",
            "redis+sentinel://user:dbsecret@a.example:26379?sentinel_password=sentsecret",
        ],
    )
    def test_malformed_url_errors_do_not_echo_credentials(self, monkeypatch: pytest.MonkeyPatch, url: str) -> None:
        """Startup logs the validation error, so it must not print REDIS_URL's passwords."""
        monkeypatch.setenv("REDIS_URL", url)

        with pytest.raises(ValidationError) as exc_info:
            RedisSettings(_env_file=None)

        message = str(exc_info.value)
        assert "dbsecret" not in message
        assert "sentsecret" not in message
        assert "input_value" not in message


class TestRedisSentinelTLS:
    """Test the rediss+sentinel:// scheme."""

    def test_plain_sentinel_scheme_has_tls_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """redis+sentinel:// stays plaintext, with no ssl options."""
        monkeypatch.setenv("REDIS_URL", "redis+sentinel://a.example:26379/mymaster")

        sentinel = RedisSettings(_env_file=None).sentinel

        assert sentinel is not None
        assert sentinel.ssl is False
        assert sentinel.ssl_options == {}

    def test_tls_scheme_enables_ssl(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """rediss+sentinel:// turns TLS on for both hops."""
        monkeypatch.setenv("REDIS_URL", "rediss+sentinel://a.example:26379/mymaster/2")

        sentinel = RedisSettings(_env_file=None).sentinel

        assert sentinel is not None
        assert sentinel.ssl is True
        assert sentinel.db == 2

    def test_hostname_verification_defaults_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Pinned, not inherited: redis-py's async default was False before 6.0."""
        monkeypatch.setenv("REDIS_URL", "rediss+sentinel://a.example:26379/mymaster")

        sentinel = RedisSettings(_env_file=None).sentinel

        assert sentinel is not None
        assert sentinel.ssl_options["ssl_check_hostname"] is True

    def test_explicit_hostname_verification_wins_over_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The operator can still turn it off deliberately."""
        monkeypatch.setenv("REDIS_URL", "rediss+sentinel://a.example:26379/mymaster?ssl_check_hostname=false")

        sentinel = RedisSettings(_env_file=None).sentinel

        assert sentinel is not None
        assert sentinel.ssl_options["ssl_check_hostname"] is False

    def test_tls_options_are_collected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The ssl_* parameters use redis-py's own names and reach the config."""
        monkeypatch.setenv(
            "REDIS_URL",
            "rediss+sentinel://a.example:26379/mymaster"
            "?ssl_ca_certs=/certs/ca.pem&ssl_certfile=/certs/c.pem&ssl_keyfile=/certs/k.pem"
            "&ssl_cert_reqs=required&ssl_check_hostname=true",
        )

        sentinel = RedisSettings(_env_file=None).sentinel

        assert sentinel is not None
        assert sentinel.ssl_options == {
            "ssl_ca_certs": "/certs/ca.pem",
            "ssl_cert_reqs": "required",
            "ssl_certfile": "/certs/c.pem",
            "ssl_check_hostname": True,
            "ssl_keyfile": "/certs/k.pem",
        }

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("true", True), ("1", True), ("yes", True), ("false", False), ("0", False), ("off", False)],
    )
    def test_ssl_check_hostname_boolean_forms(self, monkeypatch: pytest.MonkeyPatch, raw: str, expected: bool) -> None:
        """Hostname verification is a boolean, spelled the usual several ways."""
        monkeypatch.setenv("REDIS_URL", f"rediss+sentinel://a.example:26379/mymaster?ssl_check_hostname={raw}")

        sentinel = RedisSettings(_env_file=None).sentinel

        assert sentinel is not None
        assert sentinel.ssl_options["ssl_check_hostname"] is expected

    def test_tls_options_rejected_on_plaintext_scheme(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Asking for TLS options without the TLS scheme is a misconfiguration."""
        monkeypatch.setenv("REDIS_URL", "redis+sentinel://a.example:26379/mymaster?ssl_ca_certs=/ca.pem")

        with pytest.raises(ValidationError, match=r"need the rediss\+sentinel:// scheme"):
            RedisSettings(_env_file=None)


class TestRedisRedactedURL:
    """REDIS_URL as logged must never carry credentials."""

    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("redis://localhost:6379/0", "redis://localhost:6379"),
            ("rediss://user:s3cret@cache.example.com:6380/1", "rediss://cache.example.com:6380"),
            (
                "redis+sentinel://u:datapw@a.example:26379,b.example:26380/mymaster/2"
                "?sentinel_username=s&sentinel_password=sentpw",
                "redis+sentinel://a.example:26379,b.example:26380",
            ),
            (
                "rediss+sentinel://:datapw@[::1]:26379/mymaster?sentinel_password=sentpw&ssl_ca_certs=/ca.pem",
                "rediss+sentinel://[::1]:26379",
            ),
            (
                "redis+cluster://u:datapw@a.example:6379,b.example:6380/0",
                "redis+cluster://a.example:6379,b.example:6380",
            ),
            (
                "rediss+cluster://:datapw@[::1]:6379?ssl_ca_certs=/ca.pem",
                "rediss+cluster://[::1]:6379",
            ),
        ],
    )
    def test_keeps_only_scheme_and_hosts(self, monkeypatch: pytest.MonkeyPatch, url: str, expected: str) -> None:
        """Userinfo, path and query are dropped; the scheme and every host remain."""
        monkeypatch.setenv("REDIS_URL", url)

        redacted = RedisSettings(_env_file=None).redacted_url

        assert redacted == expected
        assert "pw" not in redacted


class TestRedisClusterURL:
    """Test the optional redis+cluster:// and rediss+cluster:// schemes on REDIS_URL."""

    @pytest.mark.parametrize(
        "url",
        [
            "redis://localhost:6379/0",
            "rediss://cache.example.com:6380/0",
            "redis+sentinel://a.example:26379/mymaster/0",
        ],
    )
    def test_non_cluster_urls_have_no_cluster_config(self, monkeypatch: pytest.MonkeyPatch, url: str) -> None:
        """Direct and sentinel schemes leave cluster config unset."""
        monkeypatch.setenv("REDIS_URL", url)
        assert RedisSettings(_env_file=None).cluster is None

    def test_parses_multiple_seeds_and_default_port(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Comma-separated seed endpoints default bare hosts to port 6379."""
        monkeypatch.setenv("REDIS_URL", "redis+cluster://a.example,b.example:6380,c.example:6381")

        cluster = RedisSettings(_env_file=None).cluster

        assert cluster is not None
        assert cluster.hosts == (("a.example", 6379), ("b.example", 6380), ("c.example", 6381))
        assert cluster.username is None
        assert cluster.password is None
        assert cluster.ssl is False
        assert cluster.ssl_options == {}

    def test_parses_bracketed_ipv6_and_credentials(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """IPv6 literals and percent-encoded userinfo parse cleanly."""
        monkeypatch.setenv("REDIS_URL", "redis+cluster://appuser:p%40ss%23word@[::1]:6379,[fd00::2]/0")

        cluster = RedisSettings(_env_file=None).cluster

        assert cluster is not None
        assert cluster.hosts == (("::1", 6379), ("fd00::2", 6379))
        assert cluster.username == "appuser"
        assert cluster.password == "p@ss#word"

    @pytest.mark.parametrize("path", ["", "/", "/0"])
    def test_accepts_empty_or_db_zero_path(self, monkeypatch: pytest.MonkeyPatch, path: str) -> None:
        """Cluster mode allows omitted path or explicit /0."""
        monkeypatch.setenv("REDIS_URL", f"redis+cluster://a.example:6379{path}")
        assert RedisSettings(_env_file=None).cluster is not None

    @pytest.mark.parametrize(
        ("url", "match"),
        [
            ("redis+cluster://a.example:6379/1", "only supports database 0"),
            ("redis+cluster://a.example:6379/notadb", "Non-integer database index"),
            ("redis+cluster://a.example:6379/0/extra", "too many path segments"),
            ("redis+cluster://", "names no cluster endpoints"),
            ("redis+cluster://a.example:99999", "Port out of range"),
            ("redis+cluster://a.example:abc", "Non-integer port"),
            ("redis+cluster://a.example:6379?ssl_ca_certs=/ca.pem", r"need the rediss\+cluster:// scheme"),
            ("redis+cluster://a.example:6379?unknown=1", "Unsupported query parameters"),
            ("rediss+cluster://a.example:6379?ssl_ca_path=/certs", "Unsupported query parameters"),
            ("rediss+cluster://a.example:6379?ssl_password=secret", "Unsupported query parameters"),
        ],
    )
    def test_rejects_invalid_cluster_urls_at_startup(
        self, monkeypatch: pytest.MonkeyPatch, url: str, match: str
    ) -> None:
        """Malformed cluster URLs fail validation before any connection attempt."""
        monkeypatch.setenv("REDIS_URL", url)

        with pytest.raises(ValidationError, match=match):
            RedisSettings(_env_file=None)

    def test_rejects_an_endpoint_without_a_host(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("REDIS_URL", "redis+cluster://a.example:6379,:6380")

        with pytest.raises(ValidationError, match="Cluster endpoint in REDIS_URL is missing a host: `:6380`"):
            RedisSettings(_env_file=None)

    @pytest.mark.parametrize(
        ("hosts", "match"),
        [
            ("[::1", "Malformed IPv6 cluster endpoint in REDIS_URL: `\\[::1` -- missing closing bracket"),
            ("[::1]6379", "Malformed cluster endpoint in REDIS_URL: `\\[::1]6379`"),
        ],
    )
    def test_split_hosts_rejects_malformed_ipv6(self, hosts: str, match: str) -> None:
        """urlsplit rejects these before the helper sees them, so only a direct call reaches the guard."""
        with pytest.raises(ValueError, match=match):
            _split_hosts(hosts, default_port=6379, kind="cluster")

    def test_validation_error_does_not_echo_password(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """hide_input_in_errors keeps cluster passwords out of validation errors."""
        monkeypatch.setenv("REDIS_URL", "redis+cluster://user:s3cr3tpass@a.example:6379/1")

        with pytest.raises(ValidationError) as exc_info:
            RedisSettings(_env_file=None)

        assert "s3cr3tpass" not in str(exc_info.value)

    def test_tls_scheme_parses_options_and_pins_check_hostname(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """rediss+cluster:// forwards supported ssl_* options and enables hostname checks by default."""
        monkeypatch.setenv(
            "REDIS_URL",
            "rediss+cluster://a.example:6379?ssl_ca_certs=/certs/ca.pem&ssl_certfile=/certs/c.pem"
            "&ssl_keyfile=/certs/k.pem&ssl_cert_reqs=required",
        )

        cluster = RedisSettings(_env_file=None).cluster

        assert cluster is not None
        assert cluster.ssl is True
        assert cluster.ssl_options == {
            "ssl_ca_certs": "/certs/ca.pem",
            "ssl_cert_reqs": "required",
            "ssl_certfile": "/certs/c.pem",
            "ssl_check_hostname": True,
            "ssl_keyfile": "/certs/k.pem",
        }

    def test_tls_scheme_allows_disabling_hostname_verification(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Operators can opt out of hostname verification when CLUSTER SLOTS announces IPs."""
        monkeypatch.setenv("REDIS_URL", "rediss+cluster://a.example:6379?ssl_check_hostname=false")

        cluster = RedisSettings(_env_file=None).cluster

        assert cluster is not None
        assert cluster.ssl_options["ssl_check_hostname"] is False
