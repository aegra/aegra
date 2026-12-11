"""auth.assistant_access decides whether the owner predicate or the auth handler bounds assistant reads."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langgraph_sdk import Auth
from sqlalchemy.dialects import postgresql

from aegra_api import config as config_module
from aegra_api.config import ConfigError
from aegra_api.core import auth_handlers
from aegra_api.core.auth_handlers import check_assistant_access
from aegra_api.core.auth_scope import assistant_read_scope, get_assistant_access


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_module.settings.app, "AEGRA_CONFIG", None)
    get_assistant_access.cache_clear()
    yield tmp_path
    get_assistant_access.cache_clear()


def _write_auth(project: Path, auth: dict[str, Any] | None) -> None:
    data: dict[str, Any] = {"graphs": {}}
    if auth is not None:
        data["auth"] = auth
    (project / "aegra.json").write_text(json.dumps(data))


def _where(identity: str) -> tuple[str, list[Any]]:
    compiled = assistant_read_scope(identity).compile(dialect=postgresql.dialect())
    return str(compiled), list(compiled.params.values())


class TestGetAssistantAccess:
    def test_owner_without_auth_config(self, project: Path) -> None:
        _write_auth(project, None)

        assert get_assistant_access() == "owner"

    def test_owner_when_auth_does_not_set_it(self, project: Path) -> None:
        _write_auth(project, {"path": "./auth.py:auth"})

        assert get_assistant_access() == "owner"

    @pytest.mark.parametrize("mode", ["owner", "handler"])
    def test_reads_the_configured_mode(self, project: Path, mode: str) -> None:
        _write_auth(project, {"path": "./auth.py:auth", "assistant_access": mode})

        assert get_assistant_access() == mode


class TestAssistantReadScope:
    def test_owner_mode_limits_reads_to_the_caller_and_system(self, project: Path) -> None:
        _write_auth(project, {"path": "./auth.py:auth"})

        where, params = _where("alice")

        assert "assistant.user_id" in where
        assert params == ["alice", "system"]

    def test_handler_mode_leaves_the_owner_out(self, project: Path) -> None:
        _write_auth(project, {"path": "./auth.py:auth", "assistant_access": "handler"})

        where, params = _where("alice")

        assert "user_id" not in where
        assert where == "true"
        assert params == []


class TestCheckAssistantAccess:
    def test_owner_mode_needs_no_handler(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write_auth(project, {"path": "./auth.py:auth"})
        monkeypatch.setattr(auth_handlers, "get_auth_instance", lambda: None)

        check_assistant_access()

    def test_handler_mode_without_an_auth_module_refuses(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write_auth(project, {"assistant_access": "handler"})
        monkeypatch.setattr(auth_handlers, "get_auth_instance", lambda: None)

        with pytest.raises(ConfigError, match="no auth module is loaded"):
            check_assistant_access()

    def test_handler_mode_without_a_search_handler_refuses(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_auth(project, {"path": "./auth.py:auth", "assistant_access": "handler"})
        auth = Auth()

        @auth.on.assistants.read
        async def read(ctx: Any, value: Any) -> dict[str, str]:
            return {"team": "red"}

        monkeypatch.setattr(auth_handlers, "get_auth_instance", lambda: auth)

        with pytest.raises(ConfigError, match=r"assistants\.search"):
            check_assistant_access()

    def test_handler_mode_without_any_assistants_handler_names_both(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_auth(project, {"path": "./auth.py:auth", "assistant_access": "handler"})
        auth = Auth()

        @auth.on.threads.read
        async def read(ctx: Any, value: Any) -> bool:
            return True

        monkeypatch.setattr(auth_handlers, "get_auth_instance", lambda: auth)

        with pytest.raises(ConfigError, match=r"assistants\.read, assistants\.search"):
            check_assistant_access()

    def test_handler_mode_with_read_and_search_handlers_starts(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_auth(project, {"path": "./auth.py:auth", "assistant_access": "handler"})
        auth = Auth()

        @auth.on.assistants.read
        async def read(ctx: Any, value: Any) -> dict[str, str]:
            return {"team": "red"}

        @auth.on.assistants.search
        async def search(ctx: Any, value: Any) -> dict[str, str]:
            return {"team": "red"}

        monkeypatch.setattr(auth_handlers, "get_auth_instance", lambda: auth)

        check_assistant_access()

    @pytest.mark.parametrize("scope", ["global", "resource", "action"])
    def test_handler_mode_accepts_a_broader_handler_that_covers_both(
        self, project: Path, monkeypatch: pytest.MonkeyPatch, scope: str
    ) -> None:
        _write_auth(project, {"path": "./auth.py:auth", "assistant_access": "handler"})
        auth = Auth()

        async def allow(ctx: Any, value: Any) -> bool:
            return True

        if scope == "global":
            auth.on(allow)
        elif scope == "resource":
            auth.on.assistants(allow)
        else:
            auth.on(resources="*", actions=["read", "search"])(allow)
        monkeypatch.setattr(auth_handlers, "get_auth_instance", lambda: auth)

        check_assistant_access()
