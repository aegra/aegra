"""Which assistant queries carry the owner predicate under each auth.assistant_access mode.

In "owner" mode every read keeps ``user_id == caller OR user_id == 'system'`` under the
handler's filter. In "handler" mode reads and run lookups keep only the handler's filter,
while update, delete and set-latest stay scoped to the owner in both modes.
"""

import json
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from langgraph_sdk import Auth
from sqlalchemy.dialects import postgresql

from aegra_api import config as config_module
from aegra_api.core import auth_handlers
from aegra_api.core.auth_scope import get_assistant_access
from aegra_api.models import AssistantSearchRequest, AssistantUpdate
from aegra_api.models.auth import User
from aegra_api.models.crons import CronCreate
from aegra_api.models.runs import RunCreate
from aegra_api.services import run_preparation
from aegra_api.services.assistant_service import AssistantService
from aegra_api.services.cron_service import CronService
from aegra_api.services.run_preparation import _authorize_assistant_read, _prepare_run

CALLER = User(identity="bob", display_name="Bob")
TEAM_FILTER = {"team": "red"}


@pytest.fixture(params=["owner", "handler"])
def mode(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Run the test once per mode, set through aegra.json the way a deployment sets it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_module.settings.app, "AEGRA_CONFIG", None)
    auth: dict[str, str] = {"path": "./auth.py:auth"}
    if request.param == "handler":
        auth["assistant_access"] = "handler"
    (tmp_path / "aegra.json").write_text(json.dumps({"graphs": {}, "auth": auth}))
    get_assistant_access.cache_clear()
    yield request.param
    get_assistant_access.cache_clear()


@pytest.fixture(autouse=True)
def team_handlers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real Auth whose assistants.read and assistants.search scope to one team."""
    auth = Auth()

    @auth.on.assistants.read
    async def read(ctx: Any, value: Any) -> dict[str, str]:
        return TEAM_FILTER

    @auth.on.assistants.search
    async def search(ctx: Any, value: Any) -> dict[str, str]:
        return TEAM_FILTER

    monkeypatch.setattr(auth_handlers, "get_auth_instance", lambda: auth)


def _recording_session(seen: list[Any]) -> AsyncMock:
    """Every query finds nothing; each statement is kept for inspection."""
    session = AsyncMock()
    session.add = Mock()

    async def scalar(stmt: Any) -> None:
        seen.append(stmt)
        return None

    async def scalars(stmt: Any) -> Mock:
        seen.append(stmt)
        result = Mock()
        result.all.return_value = []
        return result

    session.scalar.side_effect = scalar
    session.scalars.side_effect = scalars
    return session


def _where(stmt: Any) -> tuple[str, list[Any]]:
    compiled = stmt.whereclause.compile(dialect=postgresql.dialect())
    return str(compiled), list(compiled.params.values())


async def _swallow_404(call: Awaitable[Any]) -> None:
    try:
        await call
    except HTTPException as exc:
        assert exc.status_code == 404, exc.detail


def _assistant_service(session: AsyncMock) -> AssistantService:
    return AssistantService(session, CALLER, Mock())


ReadCall = Callable[[AsyncMock], Awaitable[Any]]

FILTERED_READS: dict[str, ReadCall] = {
    "list": lambda s: _assistant_service(s).list_assistants(),
    "search": lambda s: _assistant_service(s).search_assistants(AssistantSearchRequest()),
    "count": lambda s: _assistant_service(s).count_assistants(AssistantSearchRequest()),
    "get": lambda s: _assistant_service(s).get_assistant("a-1"),
    "versions": lambda s: _assistant_service(s).list_assistant_versions("a-1"),
    "run_or_cron_authorization": lambda s: _authorize_assistant_read(CALLER, "a-1", session=s),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("site", sorted(FILTERED_READS))
async def test_read_keeps_the_handler_filter_and_drops_the_owner_only_in_handler_mode(
    mode: str, site: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_preparation, "get_langgraph_service", lambda: Mock(list_graphs=Mock(return_value={})))
    seen: list[Any] = []

    await _swallow_404(FILTERED_READS[site](_recording_session(seen)))

    where, params = _where(seen[-1])
    assert "@>" in where and TEAM_FILTER in params, f"{site} lost the handler filter"
    if mode == "owner":
        assert "assistant.user_id" in where
        assert "bob" in params and "system" in params
    else:
        assert "user_id" not in where, f"{site} kept the owner predicate in handler mode"


async def _prepare_run_lookup(session: AsyncMock) -> None:
    await _prepare_run(session, "t-1", RunCreate(assistant_id="a-1", input={}), CALLER, initial_status="pending")


async def _cron_create_lookup(session: AsyncMock) -> None:
    service = CronService(session, Mock(list_graphs=Mock(return_value={})))
    await service.create_cron(CronCreate(assistant_id="a-1", schedule="0 0 * * *", input={}), CALLER.identity)


AUTHORIZED_LOOKUPS: dict[str, ReadCall] = {"run": _prepare_run_lookup, "cron_create": _cron_create_lookup}


@pytest.mark.asyncio
@pytest.mark.parametrize("site", sorted(AUTHORIZED_LOOKUPS))
async def test_lookup_after_authorization_finds_by_id_alone_in_handler_mode(
    mode: str, site: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs, firings and cron creates look the assistant up after assistants.read already ran."""
    monkeypatch.setattr(run_preparation, "get_langgraph_service", lambda: Mock(list_graphs=Mock(return_value={})))
    seen: list[Any] = []

    await _swallow_404(AUTHORIZED_LOOKUPS[site](_recording_session(seen)))

    where, params = _where(seen[-1])
    assert "assistant.assistant_id" in where and "a-1" in params
    if mode == "owner":
        assert "assistant.user_id" in where
        assert "bob" in params and "system" in params
    else:
        assert "user_id" not in where, f"{site} kept the owner predicate in handler mode"


WRITES: dict[str, ReadCall] = {
    "update": lambda s: _assistant_service(s).update_assistant("a-1", AssistantUpdate()),
    "delete": lambda s: _assistant_service(s).delete_assistant("a-1"),
    "set_latest": lambda s: _assistant_service(s).set_assistant_latest("a-1", 1),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("site", sorted(WRITES))
async def test_write_stays_scoped_to_the_owner_in_both_modes(mode: str, site: str) -> None:
    seen: list[Any] = []

    await _swallow_404(WRITES[site](_recording_session(seen)))

    where, params = _where(seen[-1])
    assert "assistant.user_id" in where
    assert "bob" in params
    assert "system" not in params, f"{site} lets a caller write a built-in assistant"
