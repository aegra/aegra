"""Every declared run status is either still active or terminal, so no status can make a waiter hang."""

from typing import get_args

from aegra_api.models.enums import TERMINAL_RUN_STATUSES, RunStatus
from aegra_api.services.run_status import ACTIVE_RUN_STATES


def test_every_declared_run_status_is_active_or_terminal() -> None:
    assert set(get_args(RunStatus)) == set(ACTIVE_RUN_STATES) | TERMINAL_RUN_STATUSES


def test_no_run_status_is_both_active_and_terminal() -> None:
    assert not set(ACTIVE_RUN_STATES) & TERMINAL_RUN_STATUSES


def test_timeout_is_terminal() -> None:
    assert "timeout" in TERMINAL_RUN_STATUSES
