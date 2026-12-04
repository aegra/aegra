"""Routes under auth.assistant_access: the handler still decides in "handler" mode, only the owner predicate goes.

A deny from assistants.read or assistants.search stops every read, run and cron create or
update in both modes. A filter keeps applying; what changes is whether the owner predicate sits under it.
"""

import json
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from langgraph_sdk import Auth
from sqlalchemy.dialects import postgresql

from aegra_api import config as config_module
from aegra_api.api import assistants, crons, stateless_runs
from aegra_api.core import auth_handlers, auth_scope
from aegra_api.core.auth_enforcement import apply_auth_enforcement, reset_dispatch_state
from aegra_api.core.auth_scope import get_assistant_access
from aegra_api.core.orm import get_session
from aegra_api.services.cron_service import CronService
from tests.fixtures.clients import create_test_app, make_client


@pytest.fixture(autouse=True)
def _clear_dispatch_state() -> Iterator[None]:
    reset_dispatch_state()
    yield
    reset_dispatch_state()


@pytest.fixture(params=["owner", "handler"])
def mode(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_module.settings.app, "AEGRA_CONFIG", None)
    auth: dict[str, str] = {"path": "./auth.py:auth"}
    if request.param == "handler":
        auth["assistant_access"] = "handler"
    (tmp_path / "aegra.json").write_text(json.dumps({"graphs": {}, "auth": auth}))
    get_assistant_access.cache_clear()
    yield request.param
    get_assistant_access.cache_clear()


def _recording_session(seen: list[Any]) -> Callable[[], AsyncIterator[AsyncMock]]:
    async def session() -> AsyncIterator[AsyncMock]:
        mock = AsyncMock()

        async def scalar(stmt: Any) -> None:
            seen.append(stmt)
            return None

        mock.scalar.side_effect = scalar
        yield mock

    return session


def _build_app(auth: Auth, monkeypatch: pytest.MonkeyPatch, seen: list[Any]) -> FastAPI:
    monkeypatch.setattr(auth_handlers, "get_auth_instance", lambda: auth)
    # A refused stateless run cleans up its ephemeral thread; that cleanup is not under test here.
    monkeypatch.setattr(stateless_runs, "delete_thread_by_id", AsyncMock())
    # A cron update re-checks the stored cron's assistant on a session it opens itself.
    stored = SimpleNamespace(assistant_id="a-1", thread_id=None, payload={"input": {}}, enabled=False)
    monkeypatch.setattr(CronService, "get_owned_cron", AsyncMock(return_value=stored))
    monkeypatch.setattr(auth_scope, "get_session_maker", lambda: asynccontextmanager(_recording_session(seen)))
    app = create_test_app(include_threads=False)
    for module in (assistants, crons):
        app.include_router(module.router)
    app.dependency_overrides[get_session] = _recording_session(seen)
    apply_auth_enforcement(app)
    return app


def _deny(action: str) -> Auth:
    auth = Auth()

    async def deny(ctx: Any, value: Any) -> bool:
        return False

    getattr(auth.on.assistants, action)(deny)
    return auth


Route = tuple[str, str, dict[str, Any] | None]

READ_ROUTES: list[Route] = [
    ("GET", "/assistants/a-1", None),
    ("GET", "/assistants/a-1/schemas", None),
    ("GET", "/assistants/a-1/graph", None),
    ("GET", "/assistants/a-1/subgraphs", None),
    ("POST", "/threads/t-1/runs", {"assistant_id": "a-1", "input": {}}),
    ("POST", "/runs", {"assistant_id": "a-1", "input": {}}),
    ("POST", "/runs/crons", {"assistant_id": "a-1", "schedule": "0 0 * * *", "input": {}}),
    ("PATCH", "/runs/crons/c-1", {"enabled": True}),
]

SEARCH_ROUTES: list[Route] = [
    ("GET", "/assistants", None),
    ("POST", "/assistants/search", {}),
    ("POST", "/assistants/count", {}),
    ("POST", "/assistants/a-1/versions", {}),
]


@pytest.mark.parametrize(("method", "path", "body"), READ_ROUTES)
def test_assistants_read_deny_still_stops_the_route(
    *, mode: str, method: str, path: str, body: dict[str, Any] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(_deny("read"), monkeypatch, [])

    with make_client(app) as client:
        response = client.request(method, path, json=body)

    assert response.status_code == 403, f"{mode} mode: {method} {path} skipped assistants.read"


@pytest.mark.parametrize(("method", "path", "body"), SEARCH_ROUTES)
def test_assistants_search_deny_still_stops_the_route(
    *, mode: str, method: str, path: str, body: dict[str, Any] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(_deny("search"), monkeypatch, [])

    with make_client(app) as client:
        response = client.request(method, path, json=body)

    assert response.status_code == 403, f"{mode} mode: {method} {path} skipped assistants.search"


def _admit_everyone() -> Auth:
    auth = Auth()

    @auth.on.assistants.search
    async def admit(ctx: Any, value: Any) -> None:
        return None

    return auth


def test_unfiltered_count_selects_from_the_assistant_table(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    app = _build_app(_admit_everyone(), monkeypatch, seen)

    with make_client(app) as client:
        response = client.post("/assistants/count", json={})

    assert response.status_code == 200
    compiled = seen[-1].compile(dialect=postgresql.dialect())
    sql, params = str(compiled), list(compiled.params.values())
    assert "FROM assistant" in sql
    if mode == "owner":
        assert "assistant.user_id" in sql and "test-user" in params
    else:
        assert "user_id" not in sql


def _team_filter_auth() -> Auth:
    auth = Auth()

    @auth.on.assistants.read
    async def scope(ctx: Any, value: Any) -> dict[str, str]:
        return {"team": "red"}

    return auth


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", "/assistants/a-1", None),
        ("POST", "/threads/t-1/runs", {"assistant_id": "a-1", "input": {}}),
        ("POST", "/runs/crons", {"assistant_id": "a-1", "schedule": "0 0 * * *", "input": {}}),
        ("PATCH", "/runs/crons/c-1", {"enabled": True}),
    ],
)
def test_assistant_the_filter_hides_is_a_404_and_the_owner_goes_only_in_handler_mode(
    *, mode: str, method: str, path: str, body: dict[str, Any] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []
    app = _build_app(_team_filter_auth(), monkeypatch, seen)

    with make_client(app) as client:
        response = client.request(method, path, json=body)

    assert response.status_code == 404
    assert "Assistant 'a-1' not found" in response.text
    compiled = seen[-1].whereclause.compile(dialect=postgresql.dialect())
    where, params = str(compiled), list(compiled.params.values())
    assert "@>" in where and {"team": "red"} in params
    if mode == "owner":
        assert "assistant.user_id" in where and "test-user" in params
    else:
        assert "user_id" not in where


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("PATCH", "/assistants/a-1", {"name": "renamed"}),
        ("DELETE", "/assistants/a-1", None),
        ("POST", "/assistants/a-1/latest", {"version": 1}),
    ],
)
def test_write_routes_stay_with_the_owner(
    *, mode: str, method: str, path: str, body: dict[str, Any] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []
    app = _build_app(Auth(), monkeypatch, seen)

    with make_client(app) as client:
        response = client.request(method, path, json=body)

    assert response.status_code == 404
    compiled = seen[-1].whereclause.compile(dialect=postgresql.dialect())
    assert "assistant.user_id" in str(compiled)
    assert "test-user" in compiled.params.values()


def _refuse_set_latest() -> Auth:
    auth = Auth()

    @auth.on.assistants.update
    async def refuse_a_version(ctx: Any, value: Any) -> bool | None:
        if value.get("version") is not None:
            return False
        return None

    return auth


def test_an_update_handler_can_refuse_set_latest_and_still_pass_an_update(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(_refuse_set_latest(), monkeypatch, [])

    with make_client(app) as client:
        promoted = client.post("/assistants/a-1/latest", json={"version": 1})
        patched = client.patch("/assistants/a-1", json={"name": "renamed"})

    assert promoted.status_code == 403
    assert patched.status_code == 404
