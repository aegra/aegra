"""Heartbeat lease tests that need a real PostgreSQL.

``_heartbeat_loop`` extends the lease and reads the run's status in one statement: an
``UPDATE ... RETURNING`` CTE beside a status subquery. Which reason the job's cancel
carries depends on what Postgres returns for each stored row, which no session fake
can show, so these tests run the real loop against real rows. They skip when no
database is reachable.
"""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from unittest.mock import patch
from uuid import uuid4

import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.services.run_executor import _lease_loss_cancellations
from aegra_api.services.worker_executor import _heartbeat_loop
from aegra_api.settings import settings

_USER_ID = "heartbeat-lease-test-user"
_WORKER = "heartbeat-lease-test-worker"
_WAIT_TIMEOUT = 10.0

Maker = async_sessionmaker[AsyncSession]


@pytest.fixture
async def maker(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Maker]:
    """Hand out a session factory on the test database, or skip without one."""
    engine = create_async_engine(settings.db.database_url)
    runs_table: str | None = None
    try:
        try:
            async with engine.begin() as conn:
                runs_table = await conn.scalar(text("SELECT to_regclass('public.runs')"))
        except Exception as exc:
            pytest.skip(f"PostgreSQL test database is unavailable: {exc}")
        if runs_table is None:
            pytest.skip("runs table is unavailable; run Alembic migrations before this DB test")

        # One second per heartbeat keeps each case to about a second of waiting.
        monkeypatch.setattr(settings.worker, "HEARTBEAT_INTERVAL_SECONDS", 1)
        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        try:
            with patch("aegra_api.services.worker_executor._get_session_maker", return_value=session_maker):
                yield session_maker
        finally:
            async with session_maker() as cleanup:
                await cleanup.execute(delete(RunORM).where(RunORM.user_id == _USER_ID))
                await cleanup.execute(delete(ThreadORM).where(ThreadORM.user_id == _USER_ID))
                await cleanup.commit()
    finally:
        await engine.dispose()


async def _store_run(maker: Maker, *, status: str, claimed_by: str | None, lease_expires_at: datetime) -> str:
    run_id = str(uuid4())
    thread_id = f"heartbeat-lease-{uuid4()}"
    async with maker() as session:
        session.add(ThreadORM(thread_id=thread_id, status="busy", metadata_json={}, user_id=_USER_ID))
        await session.flush()
        session.add(
            RunORM(
                run_id=run_id,
                thread_id=thread_id,
                status=status,
                user_id=_USER_ID,
                claimed_by=claimed_by,
                lease_expires_at=lease_expires_at,
            )
        )
        await session.commit()
    return run_id


async def _lease(maker: Maker, run_id: str) -> tuple[str | None, datetime | None]:
    async with maker() as session:
        row = (
            await session.execute(select(RunORM.claimed_by, RunORM.lease_expires_at).where(RunORM.run_id == run_id))
        ).one()
    return row.claimed_by, row.lease_expires_at


async def _wait_for_extension(maker: Maker, run_id: str, previous_expiry: datetime) -> None:
    while True:
        _, expiry = await _lease(maker, run_id)
        if expiry is not None and expiry > previous_expiry:
            return
        await asyncio.sleep(0.1)


async def _job(received: list[object]) -> None:
    """Stand in for a running graph and record the message its cancel carries."""
    try:
        await asyncio.sleep(3600)
    except asyncio.CancelledError as exc:
        received.append(exc.args[0] if exc.args else None)
        raise


@pytest.mark.asyncio
async def test_extends_the_lease_of_a_row_this_worker_owns(maker: Maker) -> None:
    previous_expiry = datetime.now(UTC) + timedelta(seconds=5)
    run_id = await _store_run(maker, status="running", claimed_by=_WORKER, lease_expires_at=previous_expiry)
    received: list[object] = []
    job = asyncio.create_task(_job(received))
    heartbeat = asyncio.create_task(_heartbeat_loop(run_id, _WORKER, job_task=job))
    try:
        await asyncio.wait_for(_wait_for_extension(maker, run_id, previous_expiry), timeout=_WAIT_TIMEOUT)
        assert not heartbeat.done()
        assert not job.done()
    finally:
        heartbeat.cancel()
        job.cancel()
        await asyncio.gather(heartbeat, job, return_exceptions=True)

    claimed_by, expiry = await _lease(maker, run_id)
    assert claimed_by == _WORKER
    assert expiry is not None and expiry > previous_expiry
    assert received == [None]
    assert run_id not in _lease_loss_cancellations


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "claimed_by", "expected_reason"),
    [
        ("running", "another-worker", "lease_lost"),
        ("pending", None, "lease_lost"),
        ("interrupted", None, "cancel"),
        ("success", None, "cancel"),
        ("error", None, "cancel"),
        ("timeout", None, "cancel"),
        (None, None, "cancel"),
    ],
    ids=[
        "leased-to-another-worker",
        "requeued",
        "interrupted",
        "succeeded",
        "failed",
        "timed-out",
        "missing",
    ],
)
async def test_cancels_the_job_with_the_reason_the_row_gives(
    maker: Maker, status: str | None, claimed_by: str | None, expected_reason: str
) -> None:
    """A row this worker no longer holds cancels the job: ``lease_lost`` while another
    instance can still resume the run, ``cancel`` once it ended or its row is gone."""
    previous_expiry = datetime.now(UTC) + timedelta(seconds=5)
    if status is None:
        run_id = str(uuid4())
    else:
        run_id = await _store_run(maker, status=status, claimed_by=claimed_by, lease_expires_at=previous_expiry)
    received: list[object] = []
    job = asyncio.create_task(_job(received))
    try:
        await asyncio.wait_for(_heartbeat_loop(run_id, _WORKER, job_task=job), timeout=_WAIT_TIMEOUT)
        await asyncio.gather(job, return_exceptions=True)

        assert job.cancelled()
        assert received == [expected_reason]
        assert run_id in _lease_loss_cancellations
        if status is not None:
            # The extension matches this worker's claim only, so another holder's lease stays as stored.
            assert await _lease(maker, run_id) == (claimed_by, previous_expiry)
    finally:
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)
        _lease_loss_cancellations.discard(run_id)
