from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncSession

from aegra_api.services import run_id_reservation as module
from aegra_api.services.broker import BrokerManager
from aegra_api.services.redis_broker import RedisBrokerManager

RUN_ID = "00000000-0000-4000-8000-000000000001"


@pytest.mark.parametrize("ready", [False, None])
async def test_missing_trigger_fails_closed(ready: bool | None, monkeypatch: pytest.MonkeyPatch) -> None:
    session = AsyncMock(spec=AsyncSession)
    session.scalar.return_value = ready
    retained = AsyncMock(return_value=False)
    monkeypatch.setattr(module.broker_manager, "has_retained_run_state", retained)
    with pytest.raises(HTTPException) as caught:
        await module.validate_client_run_id(session, RUN_ID)
    assert caught.value.status_code == 503
    session.execute.assert_not_awaited()
    retained.assert_not_awaited()


async def test_legacy_runtime_state_is_reserved_without_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    session = AsyncMock(spec=AsyncSession)
    session.scalar.return_value = True
    monkeypatch.setattr(module.broker_manager, "has_retained_run_state", AsyncMock(return_value=True))
    with pytest.raises(HTTPException) as caught:
        await module.validate_client_run_id(session, RUN_ID)
    assert caught.value.status_code == 409
    session.execute.assert_awaited_once()
    assert session.execute.await_args is not None
    statement = session.execute.await_args.args[0]
    assert statement.compile().params["run_id"] == RUN_ID
    session.commit.assert_awaited_once()
    session.get.assert_not_awaited()


async def test_unavailable_legacy_state_check_does_not_allow_creation(monkeypatch: pytest.MonkeyPatch) -> None:
    session = AsyncMock(spec=AsyncSession)
    session.scalar.return_value = True
    monkeypatch.setattr(module.broker_manager, "has_retained_run_state", AsyncMock(side_effect=RedisError("offline")))
    with pytest.raises(HTTPException) as caught:
        await module.validate_client_run_id(session, RUN_ID)
    assert caught.value.status_code == 503
    session.execute.assert_not_awaited()
    session.commit.assert_not_awaited()


async def test_local_finished_broker_and_counter_are_retained() -> None:
    manager = BrokerManager()
    broker = manager.get_or_create_broker(RUN_ID)
    broker.mark_finished()
    assert await manager.has_retained_run_state(RUN_ID)
    manager.remove_broker(RUN_ID)
    assert not await manager.has_retained_run_state(RUN_ID)
    manager._event_counters[RUN_ID] = 3
    assert await manager.has_retained_run_state(RUN_ID)


async def test_redis_checks_replay_counter_and_completion_state(monkeypatch: pytest.MonkeyPatch) -> None:
    client = AsyncMock()
    client.exists.return_value = 1
    monkeypatch.setattr("aegra_api.services.redis_broker.redis_manager.get_client", lambda: client)
    manager = RedisBrokerManager()
    assert await manager.has_retained_run_state(RUN_ID)
    client.exists.assert_awaited_once_with(
        f"{manager._cache_prefix}{RUN_ID}",
        f"{manager._counter_prefix}{RUN_ID}",
        f"{manager._channel_prefix}done:{RUN_ID}",
    )


async def test_redis_local_broker_rejects_reuse_without_remote_check(monkeypatch: pytest.MonkeyPatch) -> None:
    client = AsyncMock()
    monkeypatch.setattr("aegra_api.services.redis_broker.redis_manager.get_client", lambda: client)
    manager = RedisBrokerManager()
    manager.get_or_create_broker(RUN_ID)
    assert await manager.has_retained_run_state(RUN_ID)
    client.exists.assert_not_awaited()
