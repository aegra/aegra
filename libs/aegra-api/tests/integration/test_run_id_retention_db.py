import importlib.util
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi import Request
from sqlalchemy import Connection, delete, insert, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateSchema, DropSchema

from aegra_api.api import runs as routes
from aegra_api.core.auth_deps import get_current_user
from aegra_api.core.orm import Assistant, Base, Run, Thread, get_session
from aegra_api.models import Run as RunRecord
from aegra_api.models import Thread as ThreadRecord
from aegra_api.models import User
from aegra_api.services import run_id_reservation, run_preparation, streaming_service
from aegra_api.services.broker import BrokerManager
from tests.fixtures.clients import create_test_app


@dataclass
class RetentionCase:
    http: httpx.AsyncClient
    sessions: async_sessionmaker[AsyncSession]
    broker: BrokerManager
    assistant_id: str
    legacy_run_id: str
    legacy_thread_id: str


def apply_reservation_migration(connection: Connection) -> None:
    path = Path(__file__).resolve().parents[2] / "alembic/versions/20261204000000_reserve_run_ids.py"
    spec = importlib.util.spec_from_file_location("retention_migration", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    upgrade = getattr(module, "upgrade", None)
    assert callable(upgrade)
    with Operations.context(MigrationContext.configure(connection)):
        upgrade()


@pytest.fixture
async def case(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[RetentionCase]:
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("Set DATABASE_URL to a disposable PostgreSQL test database")
    schema = f"retention_security_{uuid4().hex}"
    admin = create_async_engine(url)
    async with admin.begin() as connection:
        await connection.execute(CreateSchema(schema))
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    try:
        async with engine.begin() as connection:
            tables = [table for table in Base.metadata.sorted_tables if table.name != "run_id_reservations"]
            await connection.run_sync(lambda sync: Base.metadata.create_all(sync, tables=tables))
            legacy_run_id, legacy_thread_id, legacy_assistant_id = (str(uuid4()) for _ in range(3))
            await connection.execute(
                insert(Assistant).values(
                    assistant_id=legacy_assistant_id,
                    graph_id="legacy",
                    name="Legacy",
                    user_id="owner-a",
                    config={},
                    context={},
                )
            )
            await connection.execute(
                insert(Thread).values(thread_id=legacy_thread_id, user_id="owner-a", status="idle")
            )
            await connection.execute(
                insert(Run).values(
                    run_id=legacy_run_id,
                    thread_id=legacy_thread_id,
                    assistant_id=legacy_assistant_id,
                    user_id="owner-a",
                    status="success",
                )
            )
            await connection.run_sync(apply_reservation_migration)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        assistant_id = str(uuid4())
        async with sessions() as session:
            session.add(
                Assistant(
                    assistant_id=assistant_id,
                    graph_id="fixture",
                    name="Fixture",
                    user_id="system",
                    config={},
                    context={},
                )
            )
            await session.commit()
        broker = BrokerManager()
        monkeypatch.setattr(run_id_reservation, "broker_manager", broker)
        monkeypatch.setattr(streaming_service, "broker_manager", broker)
        monkeypatch.setattr(routes, "_get_session_maker", lambda: sessions)
        service = MagicMock()
        service.list_graphs.return_value = ["fixture"]
        monkeypatch.setattr(run_preparation, "get_langgraph_service", lambda: service)
        monkeypatch.setattr(run_preparation.executor, "submit", AsyncMock())
        app = create_test_app(include_runs=True, include_threads=True)

        async def session_dependency() -> AsyncIterator[AsyncSession]:
            async with sessions() as session:
                yield session

        async def user_dependency(request: Request) -> User:
            identity = request.headers.get("x-test-owner", "owner-a")
            assert identity in {"owner-a", "owner-b"}
            return User(identity=identity)

        app.dependency_overrides[get_session] = session_dependency
        app.dependency_overrides[get_current_user] = user_dependency
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            yield RetentionCase(client, sessions, broker, assistant_id, legacy_run_id, legacy_thread_id)
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(DropSchema(schema, cascade=True))
        await admin.dispose()


async def prepare_retired_run(case: RetentionCase, *, supplied_id: bool = True) -> tuple[str, str, str, str]:
    run_id = str(uuid4())
    marker = f"owner-a-private-{uuid4().hex}"
    first = await case.http.post("/threads", json={}, headers={"x-test-owner": "owner-a"})
    second = await case.http.post("/threads", json={}, headers={"x-test-owner": "owner-b"})
    first.raise_for_status()
    second.raise_for_status()
    thread_a, thread_b = (
        ThreadRecord.model_validate(first.json()).thread_id,
        ThreadRecord.model_validate(second.json()).thread_id,
    )
    body = {"assistant_id": case.assistant_id, "input": {}}
    if supplied_id:
        body["run_id"] = run_id
    created = await case.http.post(f"/threads/{thread_a}/runs", json=body, headers={"x-test-owner": "owner-a"})
    created.raise_for_status()
    run_id = RunRecord.model_validate(created.json()).run_id
    async with case.sessions() as session:
        await session.execute(
            update(Run).where(Run.run_id == run_id, Run.user_id == "owner-a").values(status="success")
        )
        await session.commit()
    broker = case.broker.get_or_create_broker(run_id)
    await broker.put(f"{run_id}_event_1", ("values", {"private": marker}))
    await broker.put(f"{run_id}_event_2", ("end", None))
    broker.mark_finished()
    deleted = await case.http.delete(f"/threads/{thread_a}/runs/{run_id}", headers={"x-test-owner": "owner-a"})
    assert deleted.status_code == 204
    return run_id, marker, thread_a, thread_b


@pytest.mark.parametrize("supplied_id", [True, False])
async def test_deleted_uuid_cannot_expose_another_owners_replay(case: RetentionCase, supplied_id: bool) -> None:
    run_id, marker, _thread_a, thread_b = await prepare_retired_run(case, supplied_id=supplied_id)
    response = await case.http.post(
        f"/threads/{thread_b}/runs/stream",
        json={"assistant_id": case.assistant_id, "run_id": run_id, "input": {}},
        headers={"x-test-owner": "owner-b"},
    )
    assert response.status_code == 409
    assert marker not in response.text
    case.broker.remove_broker(run_id)
    response = await case.http.post(
        f"/threads/{thread_b}/runs",
        json={"assistant_id": case.assistant_id, "run_id": run_id, "input": {}},
        headers={"x-test-owner": "owner-b"},
    )
    assert response.status_code == 409


async def test_migration_reserves_existing_identifiers(case: RetentionCase) -> None:
    deleted = await case.http.delete(
        f"/threads/{case.legacy_thread_id}/runs/{case.legacy_run_id}", headers={"x-test-owner": "owner-a"}
    )
    assert deleted.status_code == 204
    response = await case.http.post(
        f"/threads/{case.legacy_thread_id}/runs",
        json={"assistant_id": case.assistant_id, "input": {}, "run_id": case.legacy_run_id},
        headers={"x-test-owner": "owner-a"},
    )
    assert response.status_code == 409


async def test_reservation_rolls_back_with_failed_creation(case: RetentionCase) -> None:
    run_id = str(uuid4())
    async with case.sessions() as session:
        session.add(
            Run(
                run_id=run_id,
                thread_id=case.legacy_thread_id,
                assistant_id=case.assistant_id,
                user_id="owner-a",
                status="pending",
            )
        )
        await session.flush()
        await session.rollback()
    response = await case.http.post(
        f"/threads/{case.legacy_thread_id}/runs",
        json={"assistant_id": case.assistant_id, "input": {}, "run_id": run_id},
        headers={"x-test-owner": "owner-a"},
    )
    assert response.status_code == 200


async def test_disabled_trigger_fails_closed(case: RetentionCase) -> None:
    async with case.sessions() as session:
        await session.execute(text("ALTER TABLE runs DISABLE TRIGGER reserve_run_id"))
        await session.commit()
    response = await case.http.post(
        f"/threads/{case.legacy_thread_id}/runs",
        json={"assistant_id": case.assistant_id, "input": {}, "run_id": str(uuid4())},
        headers={"x-test-owner": "owner-a"},
    )
    assert response.status_code == 503


async def test_trigger_preserves_updates_and_reserves_changed_identifiers(case: RetentionCase) -> None:
    replacement = str(uuid4())
    async with case.sessions() as session:
        await session.execute(update(Run).where(Run.run_id == case.legacy_run_id).values(run_id=case.legacy_run_id))
        await session.commit()
        await session.execute(update(Run).where(Run.run_id == case.legacy_run_id).values(run_id=replacement))
        await session.commit()
        with pytest.raises(IntegrityError):
            await session.execute(update(Run).where(Run.run_id == replacement).values(run_id=case.legacy_run_id))
        await session.rollback()
        await session.execute(delete(Thread).where(Thread.thread_id == case.legacy_thread_id))
        await session.commit()
        for run_id in (case.legacy_run_id, replacement):
            reserved = await session.scalar(
                text("SELECT run_id FROM run_id_reservations WHERE run_id = :run_id"), {"run_id": run_id}
            )
            assert reserved == run_id


async def test_legacy_cached_uuid_is_reserved_after_cache_removal(case: RetentionCase) -> None:
    run_id = str(uuid4())
    broker = case.broker.get_or_create_broker(run_id)
    await broker.put(f"{run_id}_event_1", ("values", {"private": "legacy-private-marker"}))
    broker.mark_finished()
    response = await case.http.post(
        f"/threads/{case.legacy_thread_id}/runs",
        json={"assistant_id": case.assistant_id, "input": {}, "run_id": run_id},
        headers={"x-test-owner": "owner-a"},
    )
    assert response.status_code == 409
    case.broker.remove_broker(run_id)
    response = await case.http.post(
        f"/threads/{case.legacy_thread_id}/runs",
        json={"assistant_id": case.assistant_id, "input": {}, "run_id": run_id},
        headers={"x-test-owner": "owner-a"},
    )
    assert response.status_code == 409


@pytest.mark.parametrize("suffix", ["", "/stream", "/wait"])
async def test_legacy_id_rejection_leaves_thread_unchanged(case: RetentionCase, suffix: str) -> None:
    run_id = str(uuid4())
    broker = case.broker.get_or_create_broker(run_id)
    broker.mark_finished()
    original_metadata = {"unrelated": "preserve-me"}
    async with case.sessions() as session:
        thread = await session.get(Thread, case.legacy_thread_id)
        assert thread is not None
        thread.metadata_json = original_metadata.copy()
        await session.commit()
        original_status = thread.status
        original_updated_at = thread.updated_at

    response = await case.http.post(
        f"/threads/{case.legacy_thread_id}/runs{suffix}",
        json={
            "assistant_id": case.assistant_id,
            "run_id": run_id,
            "input": {"messages": [{"type": "human", "content": "must-not-update-thread"}]},
        },
        headers={"x-test-owner": "owner-a"},
    )
    assert response.status_code == 409
    async with case.sessions() as session:
        thread = await session.get(Thread, case.legacy_thread_id)
        assert thread is not None
        assert thread.metadata_json == original_metadata
        assert thread.status == original_status
        assert thread.updated_at == original_updated_at
        assert await session.get(Run, run_id) is None
        reserved = await session.scalar(
            text("SELECT run_id FROM run_id_reservations WHERE run_id = :run_id"), {"run_id": run_id}
        )
        assert reserved == run_id


async def test_reproduces_old_replay_leak_without_reservation_protection(
    case: RetentionCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, marker, _thread_a, thread_b = await prepare_retired_run(case)
    async with case.sessions() as session:
        await session.execute(text("DROP TRIGGER reserve_run_id ON runs"))
        await session.commit()
    monkeypatch.setattr(run_preparation, "validate_client_run_id", AsyncMock())
    created = await case.http.post(
        f"/threads/{thread_b}/runs",
        json={"assistant_id": case.assistant_id, "run_id": run_id, "input": {}},
        headers={"x-test-owner": "owner-b"},
    )
    assert created.status_code == 200
    replay = await case.http.get(f"/threads/{thread_b}/runs/{run_id}/stream", headers={"x-test-owner": "owner-b"})
    assert replay.status_code == 200
    assert marker in replay.text
