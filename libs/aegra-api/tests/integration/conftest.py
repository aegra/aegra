"""Integration test specific fixtures."""

from collections.abc import AsyncIterator
from contextlib import aclosing

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegra_api.core import orm
from aegra_api.settings import settings


@pytest.fixture
async def db_maker(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Keep service commits inside savepoints so closing the connection rolls back the test."""
    engine = create_async_engine(settings.db.database_url)
    try:
        try:
            conn = await engine.connect()
        except (OperationalError, OSError) as exc:
            pytest.skip(f"PostgreSQL test database is unavailable: {exc}")
        else:
            async with aclosing(conn):
                if not await conn.scalar(text("SELECT to_regclass('public.runs')")):
                    pytest.skip("Run Alembic migrations before this DB test")
                maker = async_sessionmaker(conn, expire_on_commit=False, join_transaction_mode="create_savepoint")
                monkeypatch.setattr(orm, "async_session_maker", maker)
                yield maker
    finally:
        await engine.dispose()
