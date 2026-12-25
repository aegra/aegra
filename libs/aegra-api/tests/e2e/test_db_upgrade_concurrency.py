"""Real PostgreSQL checks for the out-of-band upgrade lock."""

import asyncio
import time

import psycopg
import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore

from aegra_api.core import database
from aegra_api.settings import settings


async def _wait_for_advisory_waiter(observer: psycopg.AsyncConnection, timeout: float = 10.0) -> None:
    """Wait until another database session is blocked on an advisory lock."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        cursor = await observer.execute(
            "SELECT count(*) FROM pg_locks "
            "WHERE locktype = 'advisory' AND NOT granted "
            "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
        )
        row = await cursor.fetchone()
        assert row is not None
        if row[0]:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("upgrade did not block on the advisory lock")


@pytest.mark.e2e
async def test_concurrent_upgrade_waits_for_the_lock_holder() -> None:
    """A second upgrade waits while the first holds the session advisory lock."""
    holder = await psycopg.AsyncConnection.connect(settings.db.database_url_sync, autocommit=True)
    holder_closed = False
    upgrade = asyncio.create_task(database.upgrade_langgraph_schema())
    try:
        await holder.execute("SELECT pg_advisory_lock(%s)", (database._LANGGRAPH_SETUP_LOCK_KEY,))
        await _wait_for_advisory_waiter(holder)
        assert not upgrade.done()

        await holder.close()
        holder_closed = True

        await asyncio.wait_for(upgrade, timeout=30.0)
    finally:
        if not holder_closed:
            await holder.close()
        if not upgrade.done():
            upgrade.cancel()
            await asyncio.gather(upgrade, return_exceptions=True)


@pytest.mark.e2e
async def test_failed_upgrade_releases_the_lock_for_the_next_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed setup releases the lock so a waiting upgrade can proceed."""
    real_setup = database._setup_schema
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def flaky_setup(checkpointer: AsyncPostgresSaver, store: AsyncPostgresStore) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await release.wait()
            raise RuntimeError("setup failed")
        await real_setup(checkpointer, store)

    monkeypatch.setattr(database, "_setup_schema", flaky_setup)

    first = asyncio.create_task(database.upgrade_langgraph_schema())
    second: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=10.0)
        second = asyncio.create_task(database.upgrade_langgraph_schema())

        observer = await psycopg.AsyncConnection.connect(settings.db.database_url_sync, autocommit=True)
        try:
            await _wait_for_advisory_waiter(observer)
            assert not second.done()

            release.set()
            with pytest.raises(RuntimeError, match="setup failed"):
                await asyncio.wait_for(first, timeout=10.0)
            await asyncio.wait_for(second, timeout=30.0)
        finally:
            await observer.close()

        assert calls == 2
    finally:
        release.set()
        for task in (first, second):
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
