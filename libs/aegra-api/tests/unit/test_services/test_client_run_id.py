from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest
from asyncpg import UniqueViolationError
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from aegra_api.core.orm import Assistant as AssistantORM
from aegra_api.core.orm import Run as RunORM
from aegra_api.models import RunCreate, User
from aegra_api.services import run_preparation as mod

CLIENT_ID = UUID("00000000-0000-4000-8000-000000000001")
GENERATED_ID = UUID("00000000-0000-4000-8000-000000000002")
ASSISTANT_ID = "00000000-0000-4000-8000-000000000003"


class RunIdConflict(UniqueViolationError):
    constraint_name: str = "run_id_reservations_pkey"


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    assistant = AssistantORM(
        assistant_id=ASSISTANT_ID,
        graph_id="fixture",
        name="Fixture",
        user_id="owner",
        config={},
        context={},
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    value = AsyncMock(spec=AsyncSession)
    value.scalar.return_value = assistant
    value.add = MagicMock()
    value.get.return_value = None
    service = MagicMock()
    service.list_graphs.return_value = ["fixture"]
    monkeypatch.setattr(mod, "get_langgraph_service", lambda: service)
    monkeypatch.setattr(mod, "update_thread_metadata", AsyncMock())
    monkeypatch.setattr(mod, "set_thread_status", AsyncMock())
    monkeypatch.setattr(mod, "validate_client_run_id", AsyncMock())
    monkeypatch.setattr(mod, "uuid4", lambda: GENERATED_ID)
    return value


@pytest.fixture
def submit(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    value = AsyncMock()
    monkeypatch.setattr(mod.executor, "submit", value)
    return value


@pytest.mark.parametrize("run_id", [CLIENT_ID, None])
async def test_uses_supplied_uuid_or_generates_one(session: AsyncMock, submit: AsyncMock, run_id: UUID | None) -> None:
    request = RunCreate(assistant_id=ASSISTANT_ID, input={"value": "fixture"}, run_id=run_id)
    identity, run, job = await mod._prepare_run(
        session, "thread", request, User(identity="owner"), initial_status="pending"
    )
    expected = str(run_id or GENERATED_ID)
    assert identity == run.run_id == job.identity.run_id == expected
    assert session.add.call_args.args[0].run_id == expected
    submit.assert_awaited_once_with(job)


@pytest.mark.parametrize("run_id", ["not-a-uuid", "", 42, {}, []])
def test_rejects_invalid_client_uuid(run_id: object) -> None:
    with pytest.raises(ValidationError):
        RunCreate.model_validate({"assistant_id": ASSISTANT_ID, "input": {}, "run_id": run_id})


async def test_duplicate_id_rolls_back_and_never_submits_another_execution(
    session: AsyncMock, submit: AsyncMock
) -> None:
    existing = RunORM(run_id=str(CLIENT_ID), status="success", user_id="another-owner")
    violation = RunIdConflict("duplicate")
    database_error = ValueError("duplicate")
    database_error.__cause__ = violation
    session.commit.side_effect = IntegrityError("INSERT", None, database_error)
    session.get.return_value = existing
    request = RunCreate(assistant_id=ASSISTANT_ID, input={}, run_id=CLIENT_ID)
    with pytest.raises(HTTPException) as caught:
        await mod._prepare_run(session, "thread", request, User(identity="owner"), initial_status="pending")
    assert caught.value.status_code == 409
    assert caught.value.detail == "Run ID already exists"
    session.rollback.assert_awaited_once()
    session.get.assert_not_awaited()
    submit.assert_not_awaited()
    assert existing.status == "success"
    assert existing.user_id == "another-owner"


async def test_preserves_unrelated_integrity_failure(session: AsyncMock, submit: AsyncMock) -> None:
    failure = IntegrityError("INSERT", None, ValueError("foreign key"))
    session.commit.side_effect = failure
    request = RunCreate(assistant_id=ASSISTANT_ID, input={}, run_id=CLIENT_ID)
    with pytest.raises(IntegrityError) as caught:
        await mod._prepare_run(session, "thread", request, User(identity="owner"), initial_status="pending")
    assert caught.value is failure
    submit.assert_not_awaited()
