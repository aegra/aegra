"""Cron metadata merge tests that need a real PostgreSQL.

The property under test is what a cron update does when another transaction
commits a metadata change between the route's ownership read and the row lock
the service takes, which no session fake can show. They skip when no database
is reachable.
"""

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import asyncpg
import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegra_api.api.crons import update_cron
from aegra_api.core.auth_handlers import AuthContextWrapper
from aegra_api.core.orm import Assistant as AssistantORM
from aegra_api.core.orm import Cron as CronORM
from aegra_api.models import User
from aegra_api.models.crons import CronUpdate
from aegra_api.services.cron_service import CronService
from aegra_api.settings import settings

_USER_ID = "cron-metadata-merge-test-user"
_WAIT_TIMEOUT = 10.0

SessionFactory = Callable[[], AsyncSession]


def _user() -> User:
    return User(identity=_USER_ID)


async def _stamp_team(ctx: AuthContextWrapper, value: dict[str, Any]) -> None:
    """A crons.update handler that stamps team_id in place, as the authentication guide shows."""
    value["metadata"] = {**(value.get("metadata") or {}), "team_id": "t1"}


class PausedBeforeLock:
    """Session proxy that holds a request after its unlocked reads, just before it locks the row.

    The update route reads the cron to check ownership, then the service reads
    it again ``FOR UPDATE``. Pausing in between lets another request commit a
    change the route's read did not see. Everything else goes to the real session.
    """

    def __init__(self, session: AsyncSession, before_lock: asyncio.Event, resume: asyncio.Event) -> None:
        self._session = session
        self._before_lock = before_lock
        self._resume = resume

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    async def scalar(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        if "FOR UPDATE" in str(statement):
            self._before_lock.set()
            await self._resume.wait()
        return await self._session.scalar(statement, *args, **kwargs)


@pytest.fixture
async def sessions() -> AsyncIterator[SessionFactory]:
    """Hand out sessions on independent connections, or skip without a database."""
    engine = create_async_engine(settings.db.database_url)
    try:
        cron_table = None
        try:
            async with engine.begin() as conn:
                cron_table = await conn.scalar(text("SELECT to_regclass('public.crons')"))
        except (DBAPIError, OSError, asyncpg.PostgresError) as exc:
            pytest.skip(f"PostgreSQL test database is unavailable: {exc}")

        if cron_table is None:
            pytest.skip("crons table is unavailable; run Alembic migrations before this DB test")

        maker = async_sessionmaker(engine, expire_on_commit=False)
        try:
            yield maker
        finally:
            async with maker() as cleanup:
                await cleanup.execute(delete(AssistantORM).where(AssistantORM.user_id == _USER_ID))
                await cleanup.commit()
    finally:
        await engine.dispose()


async def _create_cron(sessions: SessionFactory, metadata: dict[str, Any]) -> str:
    assistant_id = f"cron-metadata-merge-{uuid4()}"
    cron_id = f"cron-metadata-merge-{uuid4()}"
    async with sessions() as session:
        session.add(
            AssistantORM(
                assistant_id=assistant_id,
                name=assistant_id,
                graph_id="agent",
                # Unique per test: the index on (user_id, graph_id, md5(config)) refuses a second {} config.
                config={"test_assistant": assistant_id},
                context={},
                user_id=_USER_ID,
                metadata_dict={},
                version=1,
            )
        )
        await session.flush()
        session.add(
            CronORM(
                cron_id=cron_id,
                assistant_id=assistant_id,
                user_id=_USER_ID,
                schedule="0 0 1 1 *",
                payload={},
                metadata_dict=metadata,
                enabled=False,
            )
        )
        await session.commit()
    return cron_id


async def _read_metadata(sessions: SessionFactory, cron_id: str) -> Any:
    async with sessions() as session:
        return await session.scalar(select(CronORM.metadata_dict).where(CronORM.cron_id == cron_id))


@pytest.mark.asyncio
async def test_handler_only_metadata_keeps_a_key_committed_after_the_ownership_read(
    sessions: SessionFactory,
) -> None:
    """A stamp merged onto the stored metadata must not write back what the route read before the lock."""
    cron_id = await _create_cron(sessions, {"base": 1})
    before_lock = asyncio.Event()
    resume = asyncio.Event()

    with patch("aegra_api.api.crons.handle_event", side_effect=_stamp_team):
        async with sessions() as slow, sessions() as fast:
            # The client only toggles enabled, so the handler's stamp merges onto the stored metadata.
            slow_patch = asyncio.create_task(
                update_cron(
                    cron_id,
                    CronUpdate(enabled=False),
                    user=_user(),
                    service=CronService(PausedBeforeLock(slow, before_lock, resume)),
                )
            )
            await asyncio.wait_for(before_lock.wait(), timeout=_WAIT_TIMEOUT)
            # Another client replaces the metadata and commits while the slow request waits to lock the row.
            await update_cron(
                cron_id,
                CronUpdate(metadata={"base": 1, "label": "new"}),
                user=_user(),
                service=CronService(fast),
            )
            resume.set()
            slow_response = await asyncio.wait_for(slow_patch, timeout=_WAIT_TIMEOUT)

    assert await _read_metadata(sessions, cron_id) == {"base": 1, "label": "new", "team_id": "t1"}
    assert slow_response.metadata == {"base": 1, "label": "new", "team_id": "t1"}


@pytest.mark.asyncio
async def test_client_metadata_still_replaces_the_stored_metadata(sessions: SessionFactory) -> None:
    """Metadata the client sends replaces the stored metadata and carries the handler's stamp."""
    cron_id = await _create_cron(sessions, {"base": 1, "old": True})

    with patch("aegra_api.api.crons.handle_event", side_effect=_stamp_team):
        async with sessions() as session:
            response = await update_cron(
                cron_id, CronUpdate(metadata={"new": 1}), user=_user(), service=CronService(session)
            )

    assert await _read_metadata(sessions, cron_id) == {"new": 1, "team_id": "t1"}
    assert response.metadata == {"new": 1, "team_id": "t1"}
