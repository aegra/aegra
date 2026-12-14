"""A reclaimed run gives its new attempt sole authority, even when the same worker held the old one.

This calls the lease functions directly, so it runs on the dedicated worker database: a live server's
reaper would race the test for the expired row.
"""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import psycopg
import pytest
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegra_api.core.active_runs import RunAttempt
from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.models.auth import User
from aegra_api.models.run_job import RunIdentity, RunJob
from aegra_api.services.lease_reaper import LeaseReaper
from aegra_api.services.run_status import finalize_run, start_run
from aegra_api.services.thread_state_service import ThreadValues
from aegra_api.services.worker_executor import _acquire_and_load, _renew_lease, _requeue_drained_runs
from aegra_api.settings import settings

_USER_ID = "worker-reclaim-test-user"

Maker = async_sessionmaker[AsyncSession]


@pytest.fixture
async def maker(worker_db: psycopg.AsyncConnection) -> AsyncIterator[Maker]:
    engine = create_async_engine(settings.db.database_url)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)
    try:
        with (
            patch("aegra_api.services.worker_executor._get_session_maker", return_value=session_maker),
            patch("aegra_api.services.lease_reaper._get_session_maker", return_value=session_maker),
            patch("aegra_api.services.run_status._get_session_maker", return_value=session_maker),
        ):
            yield session_maker
    finally:
        async with session_maker() as cleanup:
            await cleanup.execute(delete(ThreadORM).where(ThreadORM.user_id == _USER_ID))
            await cleanup.commit()
        await engine.dispose()


async def _seed_pending_run(maker: Maker) -> tuple[str, str]:
    thread_id, run_id = str(uuid4()), str(uuid4())
    job = RunJob(
        identity=RunIdentity(run_id=run_id, thread_id=thread_id, graph_id="graph"), user=User(identity=_USER_ID)
    )
    async with maker() as session:
        session.add(ThreadORM(thread_id=thread_id, status="busy", user_id=_USER_ID, metadata_json={}))
        await session.flush()
        session.add(
            RunORM(
                run_id=run_id,
                thread_id=thread_id,
                status="pending",
                input={},
                user_id=_USER_ID,
                execution_params=job.to_execution_params(),
            )
        )
        await session.commit()
    return thread_id, run_id


async def _expire_lease(maker: Maker, run_id: str) -> None:
    async with maker() as session:
        await session.execute(
            update(RunORM)
            .where(RunORM.run_id == run_id)
            .values(lease_expires_at=datetime.now(UTC) - timedelta(minutes=1))
        )
        await session.commit()


async def _read_state(maker: Maker, thread_id: str, run_id: str) -> tuple[RunORM, ThreadORM]:
    async with maker() as session:
        run = await session.get(RunORM, run_id)
        thread = await session.get(ThreadORM, thread_id)
    assert run is not None
    assert thread is not None
    return run, thread


@pytest.mark.parametrize("late_action", ["start", "renew", "success", "error", "interrupted"])
async def test_same_worker_reclaims_run_without_restoring_previous_authority(maker: Maker, late_action: str) -> None:
    thread_id, run_id = await _seed_pending_run(maker)
    first = RunAttempt(run_id, "worker")
    second = RunAttempt(run_id, "worker")

    assert await _acquire_and_load(first) is not None
    await _expire_lease(maker, run_id)
    assert await _renew_lease(first, 30)
    assert await LeaseReaper._recover_crashed_runs([run_id]) == ([], [])
    await _expire_lease(maker, run_id)
    assert await LeaseReaper._recover_crashed_runs([run_id]) == ([run_id], [])
    if late_action == "start":
        assert not await start_run(run_id, user_id=_USER_ID, attempt=first)
    assert (await _read_state(maker, thread_id, run_id))[0].status == "pending"

    assert await _acquire_and_load(second) is not None
    assert first.claim_id != second.claim_id
    duplicate = RunAttempt(run_id, "worker")
    assert await _acquire_and_load(duplicate) is None
    with patch("aegra_api.services.lease_reaper.redis_manager.get_client", return_value=AsyncMock()) as redis:
        await _requeue_drained_runs([first, duplicate])
        redis.return_value.rpush.assert_not_awaited()
    if late_action == "renew":
        assert not await _renew_lease(first, 30)
    elif late_action != "start":
        assert not await finalize_run(
            run_id,
            thread_id,
            user_id=_USER_ID,
            attempt=first,
            status=late_action,
            thread_status="error",
            thread_values=ThreadValues(
                values={"stale": True}, interrupts={"task": [{"value": "stale"}]}, checkpoint_id="cp-2"
            ),
            webhook_job=None,
        )
    assert first.lost
    run, thread = await _read_state(maker, thread_id, run_id)
    assert (run.claimed_by, run.status, thread.status) == (second.claim_id, "running", "busy")
    assert (thread.values_json, thread.interrupts_json, thread.values_checkpoint_id) == (None, {}, None)

    await _expire_lease(maker, run_id)
    assert await finalize_run(
        run_id,
        thread_id,
        user_id=_USER_ID,
        attempt=second,
        status="success",
        thread_status="idle",
        output={"winner": 2},
        thread_values=ThreadValues(values={"winner": 2}, interrupts={}, checkpoint_id="cp-1"),
        webhook_job=None,
    )
    run, thread = await _read_state(maker, thread_id, run_id)
    assert (thread.values_json, thread.interrupts_json, thread.values_checkpoint_id) == ({"winner": 2}, {}, "cp-1")
    assert (run.claimed_by, run.lease_expires_at, run.output, thread.status) == (None, None, {"winner": 2}, "idle")
