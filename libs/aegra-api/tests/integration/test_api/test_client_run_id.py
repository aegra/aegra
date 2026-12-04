from collections.abc import AsyncIterator
from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession

from aegra_api.api import runs as routes
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.core.orm import get_session
from aegra_api.models import Run, RunCreate
from tests.fixtures.clients import create_test_app, make_client

RUN_ID = "00000000-0000-4000-8000-000000000001"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, AsyncMock, AsyncMock]:
    app = create_test_app(include_runs=True, include_threads=False)
    session = AsyncMock(spec=AsyncSession)
    session.scalar.return_value = ThreadORM(thread_id="thread", user_id="test-user", status="idle")

    async def dependency() -> AsyncIterator[AsyncSession]:
        yield session

    app.dependency_overrides[get_session] = dependency
    now = datetime.now(UTC)
    run = Run(
        run_id=RUN_ID,
        thread_id="thread",
        assistant_id="fixture",
        status="pending",
        input={},
        config={},
        context={},
        user_id="test-user",
        created_at=now,
        updated_at=now,
    )
    prepare = AsyncMock(return_value=(RUN_ID, run, None))
    monkeypatch.setattr(routes, "_prepare_run", prepare)
    monkeypatch.setattr(routes, "_apply_create_run_auth", AsyncMock())
    return make_client(app), prepare, session


def test_passes_validated_client_uuid_to_run_preparation(client: tuple[TestClient, AsyncMock, AsyncMock]) -> None:
    http, prepare, _session = client
    response = http.post("/threads/thread/runs", json={"assistant_id": "fixture", "input": {}, "run_id": RUN_ID})
    assert response.status_code == 200
    assert response.json()["run_id"] == RUN_ID
    assert prepare.await_args is not None
    request = prepare.await_args.args[2]
    assert isinstance(request, RunCreate)
    assert request.run_id == UUID(RUN_ID)


@pytest.mark.parametrize("run_id", ["", "not-a-uuid", 42, {}, []])
def test_invalid_uuid_is_422_before_execution(client: tuple[TestClient, AsyncMock, AsyncMock], run_id: object) -> None:
    http, prepare, _session = client
    response = http.post("/threads/thread/runs", json={"assistant_id": "fixture", "input": {}, "run_id": run_id})
    assert response.status_code == 422
    prepare.assert_not_awaited()


def test_conflict_is_409(client: tuple[TestClient, AsyncMock, AsyncMock]) -> None:
    http, prepare, _session = client
    prepare.side_effect = HTTPException(status_code=409, detail="Run ID already exists")
    response = http.post("/threads/thread/runs", json={"assistant_id": "fixture", "input": {}, "run_id": RUN_ID})
    assert response.status_code == 409


def test_supplied_uuid_does_not_bypass_thread_ownership(client: tuple[TestClient, AsyncMock, AsyncMock]) -> None:
    http, prepare, session = client
    session.scalar.return_value.user_id = "another-owner"
    response = http.post("/threads/thread/runs", json={"assistant_id": "fixture", "input": {}, "run_id": RUN_ID})
    assert response.status_code == 404
    prepare.assert_not_awaited()
