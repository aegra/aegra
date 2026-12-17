"""Integration tests for GET /threads/{thread_id}/stream (route wiring; stream behavior is unit-tested)."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from aegra_api.api import threads as threads_module
from aegra_api.core.auth_deps import get_current_user, require_auth
from aegra_api.models.auth import User

_USER = "test-user"


class _Session:
    """Test session for the ownership check: the thread id if the caller owns the thread, else None."""

    def __init__(self, owner: str | None) -> None:
        self._owner = owner

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        return None

    async def scalar(self, stmt: Any) -> Any:
        assert "user_id" in str(stmt)  # ownership is checked in SQL, not after the read
        return "t1" if self._owner == _USER else None


class _FakeStream:
    """Records what the route built and sends one frame, so the response ends."""

    created: list[dict[str, Any]] = []

    def __init__(self, thread_id: str, **kwargs: Any) -> None:
        _FakeStream.created.append({"thread_id": thread_id, **kwargs})
        self._opened = False

    async def open(self) -> None:
        self._opened = True

    async def stream(self) -> AsyncGenerator[str, None]:
        assert self._opened  # the route opens it before the response starts
        yield 'event: metadata\ndata: {"run_id": "r", "attempt": 1}\nid: 5\n\n'


def _client(monkeypatch: pytest.MonkeyPatch, *, owner: str | None = _USER) -> TestClient:
    _FakeStream.created = []
    monkeypatch.setattr(threads_module, "ThreadStream", _FakeStream)
    monkeypatch.setattr(threads_module, "_get_session_maker", lambda: lambda: _Session(owner))
    app = FastAPI()
    user = User(identity=_USER)
    app.dependency_overrides[require_auth] = lambda: user
    app.dependency_overrides[get_current_user] = lambda: user
    app.include_router(threads_module.router)
    return TestClient(app)


class TestThreadStreamRoute:
    def test_defaults_to_run_modes_and_sends_location(self, monkeypatch: pytest.MonkeyPatch) -> None:
        response = _client(monkeypatch).get("/threads/t1/stream")

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["location"] == "/threads/t1/stream"
        assert "event: metadata" in response.text
        assert _FakeStream.created[0]["stream_modes"] == ["run_modes"]
        assert _FakeStream.created[0]["last_event_id"] is None

    @pytest.mark.parametrize(
        "query",
        [
            "stream_mode=lifecycle&stream_mode=state_update",
            "stream_modes=lifecycle,state_update",
            "stream_mode=%5B%22lifecycle%22%2C%22state_update%22%5D",
        ],
    )
    def test_reads_modes_the_way_each_sdk_sends_them(self, monkeypatch: pytest.MonkeyPatch, query: str) -> None:
        response = _client(monkeypatch).get(f"/threads/t1/stream?{query}")

        assert response.status_code == 200
        assert _FakeStream.created[0]["stream_modes"] == ["lifecycle", "state_update"]
        assert response.headers["location"] == f"/threads/t1/stream?{query}"

    def test_js_sdk_query_with_both_params_uses_stream_modes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        response = _client(monkeypatch).get("/threads/t1/stream?stream_mode=lifecycle&stream_modes=lifecycle")

        assert response.status_code == 200
        assert _FakeStream.created[0]["stream_modes"] == ["lifecycle"]

    def test_location_encodes_the_thread_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        response = _client(monkeypatch).get("/threads/%EC%84%9C%EC%9A%B8%3F/stream?stream_mode=lifecycle")

        assert response.status_code == 200
        assert _FakeStream.created[0]["thread_id"] == "서울?"
        assert response.headers["location"] == "/threads/%EC%84%9C%EC%9A%B8%3F/stream?stream_mode=lifecycle"

    def test_unknown_mode_is_422(self, monkeypatch: pytest.MonkeyPatch) -> None:
        response = _client(monkeypatch).get("/threads/t1/stream?stream_mode=values")

        assert response.status_code == 422
        assert _FakeStream.created == []

    @pytest.mark.parametrize(("header", "cursor"), [("123", 123), ("-", 0), ("0-0", 0), ("-1", 0), ("", None)])
    def test_last_event_id_is_the_resume_cursor(
        self, monkeypatch: pytest.MonkeyPatch, header: str, cursor: int | None
    ) -> None:
        response = _client(monkeypatch).get("/threads/t1/stream", headers={"Last-Event-ID": header})

        assert response.status_code == 200
        assert _FakeStream.created[0]["last_event_id"] == cursor

    def test_malformed_last_event_id_is_422(self, monkeypatch: pytest.MonkeyPatch) -> None:
        response = _client(monkeypatch).get("/threads/t1/stream", headers={"Last-Event-ID": "run_event_3"})

        assert response.status_code == 422

    def test_thread_not_created_yet_is_404(self, monkeypatch: pytest.MonkeyPatch) -> None:
        response = _client(monkeypatch, owner=None).get("/threads/t1/stream")

        assert response.status_code == 404
        assert _FakeStream.created == []

    def test_another_users_thread_is_404(self, monkeypatch: pytest.MonkeyPatch) -> None:
        response = _client(monkeypatch, owner="someone-else").get("/threads/t1/stream")

        assert response.status_code == 404
        assert _FakeStream.created == []
