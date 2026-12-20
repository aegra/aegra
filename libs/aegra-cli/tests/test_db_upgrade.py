"""The explicit upgrade runs both schema owners, even when startup migrations are off."""

import asyncio
from unittest.mock import patch

from click.testing import CliRunner

from aegra_cli.commands.db import db


def test_upgrade_runs_langgraph_setup_after_alembic() -> None:
    with (
        patch("aegra_api.core.migrations.run_migrations") as upgrade,
        patch(
            "aegra_api.utils.event_loop.selector_loop_factory",
            side_effect=asyncio.SelectorEventLoop,
        ) as factory,
        patch("aegra_api.core.database.upgrade_langgraph_schema") as setup,
    ):
        result = CliRunner().invoke(db, ["upgrade"])

    assert result.exit_code == 0, result.output
    upgrade.assert_called_once_with()
    factory.assert_called_once_with()
    setup.assert_awaited_once_with()


def test_failed_langgraph_setup_fails_upgrade() -> None:
    with (
        patch("aegra_api.core.migrations.run_migrations"),
        patch(
            "aegra_api.core.database.upgrade_langgraph_schema",
            side_effect=RuntimeError("setup failed"),
        ),
    ):
        result = CliRunner().invoke(db, ["upgrade"])

    assert result.exit_code == 1
    assert "Database upgrade failed" in result.output
