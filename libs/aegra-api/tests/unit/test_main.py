"""Tests for application lifespan and startup logic"""

import importlib
import json
import re
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI

import aegra_api.main as main_module
from aegra_api.config import ConfigError, HttpConfig
from aegra_api.core import auth_middleware
from aegra_api.observability.base import get_observability_manager
from aegra_api.services import run_cleanup, run_preparation, thread_hooks, webhook_policy


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lifespan_registers_otel_provider(monkeypatch):
    """Test that the lifespan function registers the OpenTelemetry provider during startup."""
    # Configure OTEL_TARGETS so the provider is enabled
    monkeypatch.setenv("OTEL_TARGETS", "LANGFUSE")

    # 1. Reload settings
    import aegra_api.settings as settings_module

    importlib.reload(settings_module)

    # 2. Reload otel module (creates new Provider class/instance)
    import aegra_api.observability.otel as otel_module

    importlib.reload(otel_module)
    # 3. Reload setup module (crucial! so it imports the NEW otel_provider)
    import aegra_api.observability.setup as setup_module
    from aegra_api.observability.otel import OpenTelemetryProvider

    importlib.reload(setup_module)

    # 4. Reload main module
    import aegra_api.main as main_module

    importlib.reload(main_module)

    # Mock all the dependencies
    with (
        patch("aegra_api.main.run_migrations_async", new_callable=AsyncMock),
        patch("aegra_api.main.db_manager") as mock_db_manager,
        patch("aegra_api.main.get_langgraph_service") as mock_get_langgraph_service,
    ):
        mock_db_manager.initialize = AsyncMock()
        mock_db_manager.close = AsyncMock()

        mock_langgraph_service = MagicMock()
        mock_langgraph_service.initialize = AsyncMock()
        mock_get_langgraph_service.return_value = mock_langgraph_service

        # Clear the manager
        manager = get_observability_manager()
        manager._providers.clear()

        mock_app = MagicMock()

        async with main_module.lifespan(mock_app):
            # Verify OpenTelemetryProvider is registered
            otel_providers = [p for p in manager._providers if isinstance(p, OpenTelemetryProvider)]
            assert len(otel_providers) == 1, "OpenTelemetry provider should be registered during lifespan startup"

        mock_db_manager.close.assert_called_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lifespan_calls_required_initialization():
    """Test that lifespan calls all required initialization functions."""
    # Reload main to ensure clean state
    import aegra_api.main as main_module

    importlib.reload(main_module)

    with (
        patch("aegra_api.main.run_migrations_async", new_callable=AsyncMock) as mock_migrations,
        patch("aegra_api.main.db_manager") as mock_db_manager,
        patch("aegra_api.main.get_langgraph_service") as mock_get_langgraph_service,
        patch("aegra_api.main.setup_observability") as mock_setup_observability,
    ):
        # Setup mocks
        mock_db_manager.initialize = AsyncMock()
        mock_db_manager.close = AsyncMock()

        mock_langgraph_service = MagicMock()
        mock_langgraph_service.initialize = AsyncMock()
        mock_get_langgraph_service.return_value = mock_langgraph_service

        mock_app = MagicMock()

        # Run the lifespan function
        async with main_module.lifespan(mock_app):
            pass

        # Verify migrations run first, then initialization
        mock_migrations.assert_called_once()
        mock_db_manager.initialize.assert_called_once()
        mock_langgraph_service.initialize.assert_called_once()

        # Verify observability setup was called
        mock_setup_observability.assert_called_once()

        # Verify cleanup
        mock_db_manager.close.assert_called_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lifespan_skips_migrations_when_disabled(monkeypatch):
    """When RUN_MIGRATIONS_ON_STARTUP=false, lifespan must not call alembic."""
    import aegra_api.main as main_module
    from aegra_api.settings import settings

    importlib.reload(main_module)

    monkeypatch.setattr(settings.app, "RUN_MIGRATIONS_ON_STARTUP", False)

    with (
        patch("aegra_api.main.run_migrations_async", new_callable=AsyncMock) as mock_migrations,
        patch("aegra_api.main.db_manager") as mock_db_manager,
        patch("aegra_api.main.get_langgraph_service") as mock_get_langgraph_service,
        patch("aegra_api.main.setup_observability"),
    ):
        mock_db_manager.initialize = AsyncMock()
        mock_db_manager.close = AsyncMock()

        mock_langgraph_service = MagicMock()
        mock_langgraph_service.initialize = AsyncMock()
        mock_get_langgraph_service.return_value = mock_langgraph_service

        async with main_module.lifespan(MagicMock()):
            pass

        mock_migrations.assert_not_called()
        # The rest of startup must still happen.
        mock_db_manager.initialize.assert_called_once()
        mock_langgraph_service.initialize.assert_called_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lifespan_runs_migrations_when_enabled(monkeypatch):
    """Default (RUN_MIGRATIONS_ON_STARTUP=true) keeps the auto-migrate behavior."""
    import aegra_api.main as main_module
    from aegra_api.settings import settings

    importlib.reload(main_module)

    monkeypatch.setattr(settings.app, "RUN_MIGRATIONS_ON_STARTUP", True)

    with (
        patch("aegra_api.main.run_migrations_async", new_callable=AsyncMock) as mock_migrations,
        patch("aegra_api.main.db_manager") as mock_db_manager,
        patch("aegra_api.main.get_langgraph_service") as mock_get_langgraph_service,
        patch("aegra_api.main.setup_observability"),
    ):
        mock_db_manager.initialize = AsyncMock()
        mock_db_manager.close = AsyncMock()

        mock_langgraph_service = MagicMock()
        mock_langgraph_service.initialize = AsyncMock()
        mock_get_langgraph_service.return_value = mock_langgraph_service

        async with main_module.lifespan(MagicMock()):
            pass

        mock_migrations.assert_called_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lifespan_starts_ttl_sweeper_when_configured() -> None:
    """The TTL sweeper starts when a TTL config resolves and stops before DB close."""
    import aegra_api.main as main_module

    importlib.reload(main_module)

    with (
        patch("aegra_api.main.run_migrations_async", new_callable=AsyncMock),
        patch("aegra_api.main.db_manager") as mock_db_manager,
        patch("aegra_api.main.get_langgraph_service") as mock_get_langgraph_service,
        patch("aegra_api.main.setup_observability"),
        patch("aegra_api.main.get_thread_ttl_config", return_value=MagicMock()),
        patch("aegra_api.main.thread_ttl_sweeper") as mock_sweeper,
    ):
        mock_db_manager.initialize = AsyncMock()
        mock_db_manager.close = AsyncMock()
        mock_langgraph_service = MagicMock()
        mock_langgraph_service.initialize = AsyncMock()
        mock_get_langgraph_service.return_value = mock_langgraph_service
        mock_sweeper.start = AsyncMock()
        mock_sweeper.stop = AsyncMock()

        async with main_module.lifespan(MagicMock()):
            mock_sweeper.start.assert_awaited_once()
            mock_sweeper.stop.assert_not_awaited()

        mock_sweeper.stop.assert_awaited_once()
        mock_db_manager.close.assert_called_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lifespan_skips_ttl_sweeper_without_config() -> None:
    """No TTL config resolved → the sweeper never starts."""
    import aegra_api.main as main_module

    importlib.reload(main_module)

    with (
        patch("aegra_api.main.run_migrations_async", new_callable=AsyncMock),
        patch("aegra_api.main.db_manager") as mock_db_manager,
        patch("aegra_api.main.get_langgraph_service") as mock_get_langgraph_service,
        patch("aegra_api.main.setup_observability"),
        patch("aegra_api.main.get_thread_ttl_config", return_value=None),
        patch("aegra_api.main.thread_ttl_sweeper") as mock_sweeper,
    ):
        mock_db_manager.initialize = AsyncMock()
        mock_db_manager.close = AsyncMock()
        mock_langgraph_service = MagicMock()
        mock_langgraph_service.initialize = AsyncMock()
        mock_get_langgraph_service.return_value = mock_langgraph_service
        mock_sweeper.start = AsyncMock()
        mock_sweeper.stop = AsyncMock()

        async with main_module.lifespan(MagicMock()):
            pass

        mock_sweeper.start.assert_not_awaited()
        mock_sweeper.stop.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lifespan_fails_before_any_db_work_on_invalid_durability_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typo in the durability default stops the boot instead of failing every run."""
    import aegra_api.main as main_module

    importlib.reload(main_module)
    # Patch the module's own settings reference: an earlier test in this file reloads aegra_api.settings.
    monkeypatch.setattr(run_preparation.settings.checkpointer, "AEGRA_CHECKPOINT_DURABILITY", "eventually")
    run_preparation.get_default_durability.cache_clear()
    try:
        with (
            patch("aegra_api.main.run_migrations_async", new_callable=AsyncMock) as mock_migrations,
            patch("aegra_api.main.db_manager") as mock_db_manager,
        ):
            mock_db_manager.initialize = AsyncMock()

            with pytest.raises(ValueError, match="AEGRA_CHECKPOINT_DURABILITY"):
                async with main_module.lifespan(MagicMock()):
                    pass

            mock_migrations.assert_not_called()
            mock_db_manager.initialize.assert_not_called()
    finally:
        run_preparation.get_default_durability.cache_clear()


def _recording(events: list[str], label: str, error: Exception | None = None) -> AsyncMock:
    """An awaitable that appends ``label`` to ``events`` when awaited, then raises ``error`` if given."""

    async def record() -> None:
        events.append(label)
        if error is not None:
            raise error

    return AsyncMock(side_effect=record)


@pytest.fixture
def lifespan_events(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace every lifespan component with a stub that logs its start/stop calls, in call order."""
    events: list[str] = []
    components = {
        "db_manager": ("db", "initialize", "close"),
        "redis_manager": ("redis", "initialize", "close"),
        "broker_manager": ("broker", "start", "stop"),
        "executor": ("executor", "start", "stop"),
        "lease_reaper": ("reaper", "start", "stop"),
        "cron_scheduler": ("cron", "start", "stop"),
        "thread_ttl_sweeper": ("ttl", "start", "stop"),
    }
    for attr, (label, start_name, stop_name) in components.items():
        stub = MagicMock()
        setattr(stub, start_name, _recording(events, f"{label}.{start_name}"))
        setattr(stub, stop_name, _recording(events, f"{label}.{stop_name}"))
        monkeypatch.setattr(main_module, attr, stub)

    # The webhook dispatcher has nothing to start; it only drains at shutdown.
    dispatcher = MagicMock()
    dispatcher.stop = _recording(events, "webhooks.stop")
    monkeypatch.setattr(main_module, "webhook_dispatcher", dispatcher)
    hooks = MagicMock()
    hooks.stop = _recording(events, "hooks.stop")
    monkeypatch.setattr(main_module, "thread_hook_dispatcher", hooks)

    graph_service = MagicMock()
    graph_service.initialize = _recording(events, "graphs.initialize")
    monkeypatch.setattr(main_module, "get_langgraph_service", lambda: graph_service)
    monkeypatch.setattr(main_module, "setup_observability", lambda: None)
    monkeypatch.setattr(main_module, "get_thread_ttl_config", MagicMock)
    # Patch the module's own settings reference: an earlier test in this file reloads aegra_api.settings.
    monkeypatch.setattr(main_module.settings.app, "RUN_MIGRATIONS_ON_STARTUP", False)
    monkeypatch.setattr(main_module.settings.redis, "REDIS_BROKER_ENABLED", True)
    monkeypatch.setattr(main_module.settings.cron, "CRON_ENABLED", True)
    return events


@pytest.mark.unit
@pytest.mark.asyncio
async def test_closes_db_manager_when_graph_load_fails(
    monkeypatch: pytest.MonkeyPatch, lifespan_events: list[str]
) -> None:
    """A graph that fails to import must still close the DB pools, or the process hangs on exit (#683)."""
    graph_service = MagicMock()
    graph_service.initialize = _recording(lifespan_events, "graphs.initialize", error=ImportError("broken graph"))
    monkeypatch.setattr(main_module, "get_langgraph_service", lambda: graph_service)

    with pytest.raises(ImportError, match="broken graph"):
        async with main_module.lifespan(MagicMock()):
            pass

    assert lifespan_events == ["db.initialize", "graphs.initialize", "db.close"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lifespan_fails_before_any_db_work_on_invalid_webhooks_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A webhook header that references an unset variable stops the boot instead of every delivery."""
    importlib.reload(main_module)
    monkeypatch.delenv("LG_WEBHOOK_TOKEN", raising=False)
    monkeypatch.setattr(
        webhook_policy,
        "load_webhooks_config",
        lambda: {"headers": {"Authorization": "Bearer ${{ env.LG_WEBHOOK_TOKEN }}"}},
    )
    webhook_policy.get_webhook_settings.cache_clear()

    with (
        patch("aegra_api.main.run_migrations_async", new_callable=AsyncMock) as mock_migrations,
        patch("aegra_api.main.db_manager") as mock_db_manager,
    ):
        mock_db_manager.initialize = AsyncMock()

        with pytest.raises(ValueError, match="LG_WEBHOOK_TOKEN"):
            async with main_module.lifespan(MagicMock()):
                pass

        mock_migrations.assert_not_called()
        mock_db_manager.initialize.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("auth_type", "config", "error", "match"),
    [
        ("custom", {"graphs": {}}, auth_middleware.AuthLoadError, "AUTH_TYPE=custom"),
        ("costum", {"graphs": {}}, auth_middleware.AuthLoadError, "Unknown AUTH_TYPE"),
        ("noop", {"graphs": {}, "auth": "./my_auth.py:auth"}, ConfigError, "must be an object"),
        ("noop", {"graphs": {}, "auth": {"paht": "./my_auth.py:auth"}}, ConfigError, "Unknown key"),
    ],
)
async def test_lifespan_fails_before_any_db_work_when_auth_settings_would_serve_anonymous(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    auth_type: str,
    config: dict[str, Any],
    error: type[Exception],
    match: str,
) -> None:
    importlib.reload(main_module)
    (tmp_path / "aegra.json").write_text(json.dumps(config))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(auth_middleware.settings.app, "AEGRA_CONFIG", None)
    monkeypatch.setattr(auth_middleware.settings.app, "AUTH_TYPE", auth_type)

    with (
        patch("aegra_api.main.run_migrations_async", new_callable=AsyncMock) as mock_migrations,
        patch("aegra_api.main.db_manager") as mock_db_manager,
    ):
        mock_db_manager.initialize = AsyncMock()

        with pytest.raises(error, match=match):
            async with main_module.lifespan(MagicMock()):
                pass

        mock_migrations.assert_not_called()
        mock_db_manager.initialize.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lifespan_fails_before_any_db_work_when_configured_auth_cannot_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A broken auth.path stops the boot, so the server never serves every caller as anonymous."""
    importlib.reload(main_module)
    (tmp_path / "my_auth.py").write_text("raise RuntimeError('boom')")
    monkeypatch.setattr(auth_middleware, "load_auth_config", lambda: {"path": "./my_auth.py:auth"})
    monkeypatch.setattr(auth_middleware, "get_config_dir", lambda: tmp_path)

    with (
        patch("aegra_api.main.run_migrations_async", new_callable=AsyncMock) as mock_migrations,
        patch("aegra_api.main.db_manager") as mock_db_manager,
    ):
        mock_db_manager.initialize = AsyncMock()

        with pytest.raises(auth_middleware.AuthLoadError, match="boom"):
            async with main_module.lifespan(MagicMock()):
                pass

        mock_migrations.assert_not_called()
        mock_db_manager.initialize.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_stops_components_in_reverse_start_order_on_shutdown(lifespan_events: list[str]) -> None:
    """Shutdown must drain the executor before closing the broker, Redis and DB it depends on.

    Webhooks drain right after the executor: runs it finalizes while draining queue their own.
    """
    async with main_module.lifespan(MagicMock()):
        pass

    assert lifespan_events == [
        "db.initialize",
        "graphs.initialize",
        "redis.initialize",
        "broker.start",
        "executor.start",
        "reaper.start",
        "cron.start",
        "ttl.start",
        "ttl.stop",
        "cron.stop",
        "reaper.stop",
        "executor.stop",
        "hooks.stop",
        "webhooks.stop",
        "broker.stop",
        "redis.close",
        "db.close",
    ]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unwinds_started_components_when_executor_start_fails(
    monkeypatch: pytest.MonkeyPatch, lifespan_events: list[str]
) -> None:
    """A failed executor start stops what already started, but not the executor or the steps after it."""
    failing_executor = MagicMock()
    failing_executor.start = _recording(lifespan_events, "executor.start", error=RuntimeError("no workers"))
    failing_executor.stop = _recording(lifespan_events, "executor.stop")
    monkeypatch.setattr(main_module, "executor", failing_executor)

    with pytest.raises(RuntimeError, match="no workers"):
        async with main_module.lifespan(MagicMock()):
            pass

    assert lifespan_events == [
        "db.initialize",
        "graphs.initialize",
        "redis.initialize",
        "broker.start",
        "executor.start",
        "hooks.stop",
        "webhooks.stop",
        "broker.stop",
        "redis.close",
        "db.close",
    ]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_keeps_stopping_remaining_components_when_one_stop_fails(
    monkeypatch: pytest.MonkeyPatch, lifespan_events: list[str]
) -> None:
    """A failing cleanup must not skip later cleanups, so the DB pools still close."""
    failing_executor = MagicMock()
    failing_executor.start = _recording(lifespan_events, "executor.start")
    failing_executor.stop = _recording(lifespan_events, "executor.stop", error=RuntimeError("stop failed"))
    monkeypatch.setattr(main_module, "executor", failing_executor)

    with pytest.raises(RuntimeError, match="stop failed"):
        async with main_module.lifespan(MagicMock()):
            pass

    assert lifespan_events == [
        "db.initialize",
        "graphs.initialize",
        "redis.initialize",
        "broker.start",
        "executor.start",
        "reaper.start",
        "cron.start",
        "ttl.start",
        "ttl.stop",
        "cron.stop",
        "reaper.stop",
        "executor.stop",
        "hooks.stop",
        "webhooks.stop",
        "broker.stop",
        "redis.close",
        "db.close",
    ]


def _patched_startup() -> tuple[MagicMock, MagicMock]:
    db = MagicMock()
    db.initialize = AsyncMock()
    db.close = AsyncMock()
    langgraph_service = MagicMock()
    langgraph_service.initialize = AsyncMock()
    return db, langgraph_service


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lifespan_fails_when_configured_thread_deleted_hook_cannot_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A broken hooks.thread_deleted stops the boot instead of serving without the cleanup it exists for."""
    importlib.reload(main_module)
    monkeypatch.setattr(thread_hooks, "load_hooks_config", lambda: {"thread_deleted": "./missing.py:on_deleted"})
    monkeypatch.setattr(thread_hooks, "get_config_dir", lambda: tmp_path)
    db, langgraph_service = _patched_startup()

    with (
        patch("aegra_api.main.run_migrations_async", new_callable=AsyncMock),
        patch("aegra_api.main.db_manager", db),
        patch("aegra_api.main.get_langgraph_service", return_value=langgraph_service),
        patch("aegra_api.main.setup_observability"),
        pytest.raises(thread_hooks.HookLoadError, match="Hook file not found"),
    ):
        async with main_module.lifespan(MagicMock()):
            pass

    # The graphs load first, so a module path under `dependencies` can resolve.
    langgraph_service.initialize.assert_awaited_once()
    db.close.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lifespan_configures_and_drains_the_thread_deleted_hook(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A loadable hook is handed to the dispatcher at startup and drained at shutdown."""
    importlib.reload(main_module)
    (tmp_path / "hooks.py").write_text("async def on_deleted(event):\n    pass\n")
    monkeypatch.setattr(thread_hooks, "load_hooks_config", lambda: {"thread_deleted": "./hooks.py:on_deleted"})
    monkeypatch.setattr(thread_hooks, "get_config_dir", lambda: tmp_path)
    db, langgraph_service = _patched_startup()

    with (
        patch("aegra_api.main.run_migrations_async", new_callable=AsyncMock),
        patch("aegra_api.main.db_manager", db),
        patch("aegra_api.main.get_langgraph_service", return_value=langgraph_service),
        patch("aegra_api.main.setup_observability"),
        patch("aegra_api.main.thread_hook_dispatcher") as dispatcher,
    ):
        dispatcher.stop = AsyncMock()
        async with main_module.lifespan(MagicMock()):
            hook = dispatcher.configure.call_args.args[0]
            assert hook.__qualname__ == "on_deleted"
            assert dispatcher.configure.call_args.kwargs["pending_deletes"] is run_cleanup.cleanup_tasks_for_shutdown
            dispatcher.stop.assert_not_awaited()

        dispatcher.stop.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_lifespan_without_hooks_key_configures_no_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """No hooks block means no hook and no change in behavior."""
    importlib.reload(main_module)
    monkeypatch.setattr(thread_hooks, "load_hooks_config", lambda: None)
    db, langgraph_service = _patched_startup()

    with (
        patch("aegra_api.main.run_migrations_async", new_callable=AsyncMock),
        patch("aegra_api.main.db_manager", db),
        patch("aegra_api.main.get_langgraph_service", return_value=langgraph_service),
        patch("aegra_api.main.setup_observability"),
        patch("aegra_api.main.thread_hook_dispatcher") as dispatcher,
    ):
        dispatcher.stop = AsyncMock()
        async with main_module.lifespan(MagicMock()):
            dispatcher.configure.assert_called_once_with(None, pending_deletes=run_cleanup.cleanup_tasks_for_shutdown)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_redis_connect_failure_logs_url_without_credentials(
    monkeypatch: pytest.MonkeyPatch, lifespan_events: list[str]
) -> None:
    """A failed Redis connect logs the endpoints, never the passwords a sentinel URL can carry."""
    monkeypatch.setattr(
        main_module.settings.redis,
        "REDIS_URL",
        "redis+sentinel://u:datapw@a.example:26379,b.example:26379/mymaster?sentinel_password=sentpw",
    )
    failing_redis = MagicMock()
    failing_redis.initialize = _recording(lifespan_events, "redis.initialize", error=ConnectionError("refused"))
    monkeypatch.setattr(main_module, "redis_manager", failing_redis)
    mock_logger = MagicMock()
    monkeypatch.setattr(main_module, "logger", mock_logger)

    with pytest.raises(ConnectionError, match="refused"):
        async with main_module.lifespan(MagicMock()):
            pass

    mock_logger.error.assert_called_once()
    logged_url = mock_logger.error.call_args.kwargs["redis_url"]
    assert logged_url == "redis+sentinel://a.example:26379,b.example:26379"
    assert "datapw" not in str(mock_logger.error.call_args)
    assert "sentpw" not in str(mock_logger.error.call_args)


@pytest.mark.unit
@pytest.mark.parametrize("sdk_version", [None, "1.29.0", "2.3.0"])
def test_mcp_unavailable(monkeypatch: pytest.MonkeyPatch, sdk_version: str | None) -> None:
    def sdk_metadata(name: str) -> str:
        if sdk_version is None:
            raise main_module.PackageNotFoundError(name)
        return sdk_version

    monkeypatch.setattr(main_module, "version", sdk_metadata)
    with patch.object(main_module, "logger") as mock_logger:
        assert not main_module._mcp_enabled(None)
    mock_logger.warning.assert_called_once()
    assert "aegra-api[mcp]" in mock_logger.warning.call_args.args[0]
    with pytest.raises(ConfigError, match="aegra-api"):
        main_module._mcp_enabled({"disable_mcp": False})


@pytest.mark.unit
def test_mcp_disabled_skips_sdk_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_module, "version", lambda name: pytest.fail("unexpected SDK lookup"))
    with patch.object(main_module, "logger") as mock_logger:
        assert not main_module._mcp_enabled({"disable_mcp": True})
    mock_logger.warning.assert_not_called()


@pytest.mark.unit
def test_mcp_installed_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_module, "version", lambda name: "1.30.0")
    assert main_module._mcp_enabled(None)
    assert main_module._mcp_enabled({"disable_mcp": False})


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.usefixtures("lifespan_events")
async def test_mcp_session_starts_only_for_the_app_that_mounted_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_module, "version", lambda name: "1.30.0")
    config: HttpConfig = {"disable_mcp": False}
    monkeypatch.setattr(main_module, "load_http_config", lambda: config)
    with patch("aegra_api.adapters.mcp_adapter.StreamableHTTPSessionManager") as manager:
        enabled = main_module.create_app()
        config["disable_mcp"] = True
        disabled = main_module.create_app()
        manager.assert_called_once()
        assert any(getattr(route, "path", None) == "/mcp" for route in enabled.routes)
        assert all(getattr(route, "path", None) != "/mcp" for route in disabled.routes)

        session = manager.return_value.run.return_value
        async with main_module.lifespan(disabled):
            session.__aenter__.assert_not_awaited()
        async with main_module.lifespan(enabled):
            session.__aenter__.assert_awaited_once()
            session.__aexit__.assert_not_awaited()
        session.__aexit__.assert_awaited_once()


@pytest.fixture
def broken_mcp_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report a compatible SDK while making the adapter module fail to import."""
    monkeypatch.setattr(main_module, "version", lambda name: "1.30.0")
    monkeypatch.setitem(sys.modules, "aegra_api.adapters.mcp_adapter", None)


@pytest.mark.unit
@pytest.mark.usefixtures("broken_mcp_adapter")
def test_create_app_gives_install_hint_when_mcp_adapter_import_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_module, "load_http_config", lambda: None)

    with pytest.raises(ConfigError, match=re.escape("aegra-api[mcp]")) as exc_info:
        main_module.create_app()

    assert isinstance(exc_info.value.__cause__, ImportError)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.usefixtures("lifespan_events")
@pytest.mark.parametrize("layout", ["root-mount", "multiple-mounts", "host"])
async def test_mcp_responds_when_lifespan_runs_on_an_embedding_app(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    monkeypatch.setattr(main_module, "load_http_config", lambda: None)
    outer = FastAPI()
    first = main_module.create_app()
    if layout == "multiple-mounts":
        nested = FastAPI()
        nested.mount("/first", first)
        nested.mount("/second", main_module.create_app())
        outer.mount("/apps", nested)
        outer.mount("/alias", first)
        paths = ["/apps/first/mcp", "/apps/second/mcp", "/alias/mcp"]
    elif layout == "host":
        outer.router.host("localhost", first)
        paths = ["/mcp"]
    else:
        outer.mount("/", first)
        paths = ["/mcp"]
    transport = httpx.ASGITransport(app=outer, raise_app_exceptions=False)

    async with (
        main_module.lifespan(outer),
        httpx.AsyncClient(transport=transport, base_url="http://localhost") as client,
    ):
        for path in paths:
            response = await client.post(
                path,
                headers={"Accept": "application/json, text/event-stream"},
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1"},
                    },
                },
            )
            assert response.status_code == 200, response.text
