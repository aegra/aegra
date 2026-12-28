"""Thread values cache tests that need a real PostgreSQL.

How Postgres orders checkpoint ids and rejects a JSONB value decides whether the cache
stays monotonic and whether a bad write can cost a run its terminal status. They skip
when no database is reachable.
"""

from collections.abc import AsyncIterator
from unittest.mock import patch
from uuid import uuid4

import pytest
from langgraph.checkpoint.base.id import uuid6
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.services.run_status import finalize_run, set_thread_values
from aegra_api.services.thread_state_service import ThreadValues
from aegra_api.settings import settings

_USER_ID = "thread-values-cache-test-user"

Maker = async_sessionmaker[AsyncSession]


@pytest.fixture
async def maker() -> AsyncIterator[Maker]:
    """Hand out a session factory on the test database, or skip without one."""
    engine = create_async_engine(settings.db.database_url)
    has_column: int | None = None
    try:
        try:
            async with engine.begin() as conn:
                has_column = await conn.scalar(
                    text(
                        "SELECT 1 FROM information_schema.columns "
                        "WHERE table_name = 'thread' AND column_name = 'values_checkpoint_id'"
                    )
                )
        except Exception as exc:  # noqa: BLE001 - any connect failure means "no database here"
            pytest.skip(f"PostgreSQL test database is unavailable: {exc}")
        if has_column is None:
            pytest.skip("thread values columns are unavailable; run Alembic migrations before this DB test")

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        try:
            yield session_maker
        finally:
            async with session_maker() as cleanup:
                await cleanup.execute(delete(ThreadORM).where(ThreadORM.user_id == _USER_ID))
                await cleanup.commit()
    finally:
        await engine.dispose()


async def _create_thread(maker: Maker, *, run_id: str | None = None) -> str:
    thread_id = f"values-cache-{uuid4()}"
    async with maker() as session:
        session.add(ThreadORM(thread_id=thread_id, status="busy", metadata_json={}, user_id=_USER_ID))
        await session.flush()
        if run_id is not None:
            session.add(RunORM(run_id=run_id, thread_id=thread_id, status="running", user_id=_USER_ID))
        await session.commit()
    return thread_id


async def _write(maker: Maker, thread_id: str, thread_values: ThreadValues, *, user_id: str = _USER_ID) -> None:
    async with maker() as session:
        await set_thread_values(session, thread_id, thread_values, user_id=user_id)
        await session.commit()


async def _cached(maker: Maker, thread_id: str) -> tuple[object, object, object]:
    async with maker() as session:
        row = (
            await session.execute(
                select(ThreadORM.values_json, ThreadORM.interrupts_json, ThreadORM.values_checkpoint_id).where(
                    ThreadORM.thread_id == thread_id
                )
            )
        ).one()
    return tuple(row)


@pytest.mark.asyncio
async def test_older_checkpoint_never_replaces_a_newer_cache(maker: Maker) -> None:
    thread_id = await _create_thread(maker)
    older, newer = str(uuid6()), str(uuid6())

    await _write(maker, thread_id, ThreadValues(values={"step": 2}, interrupts={}, checkpoint_id=newer))
    await _write(maker, thread_id, ThreadValues(values={"step": 1}, interrupts={}, checkpoint_id=older))

    assert await _cached(maker, thread_id) == ({"step": 2}, {}, newer)


@pytest.mark.asyncio
async def test_newer_checkpoint_replaces_the_cache(maker: Maker) -> None:
    thread_id = await _create_thread(maker)
    older, newer = str(uuid6()), str(uuid6())
    interrupts = {"task-1": [{"value": "approve?", "id": "int-1"}]}

    await _write(maker, thread_id, ThreadValues(values={"step": 1}, interrupts=interrupts, checkpoint_id=older))
    await _write(maker, thread_id, ThreadValues(values={"step": 2}, interrupts={}, checkpoint_id=newer))

    assert await _cached(maker, thread_id) == ({"step": 2}, {}, newer)


@pytest.mark.asyncio
async def test_another_user_cannot_write_the_cache(maker: Maker) -> None:
    thread_id = await _create_thread(maker)

    await _write(maker, thread_id, ThreadValues(values={"x": 1}, interrupts={}, checkpoint_id="cp"), user_id="other")

    assert await _cached(maker, thread_id) == (None, {}, None)


@pytest.mark.asyncio
async def test_rejected_cache_write_keeps_the_runs_terminal_status(maker: Maker) -> None:
    run_id = str(uuid4())
    thread_id = await _create_thread(maker, run_id=run_id)
    # JSONB has no NaN, so Postgres rejects this write inside finalize_run's transaction.
    rejected = ThreadValues(values={"score": float("nan")}, interrupts={}, checkpoint_id=str(uuid6()))

    with patch("aegra_api.services.run_status._get_session_maker", return_value=maker):
        finalized = await finalize_run(
            run_id,
            thread_id,
            user_id=_USER_ID,
            status="error",
            thread_status="error",
            webhook_job=None,
            thread_values=rejected,
        )

    assert finalized is True
    async with maker() as session:
        assert await session.scalar(select(RunORM.status).where(RunORM.run_id == run_id)) == "error"
        assert await session.scalar(select(ThreadORM.status).where(ThreadORM.thread_id == thread_id)) == "error"
    assert await _cached(maker, thread_id) == (None, {}, None)
