"""Integration test specific fixtures

Integration tests may use database and multiple components together.
"""

import os
from collections.abc import AsyncIterator

import psycopg
import pytest

from aegra_api.core.migrations import run_migrations_async
from aegra_api.settings import settings


@pytest.fixture
async def worker_db() -> AsyncIterator[psycopg.AsyncConnection]:
    """Use a dedicated database because the lease reaper examines all active runs."""
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("Set DATABASE_URL to a dedicated PostgreSQL test database")
    try:
        db = await psycopg.AsyncConnection.connect(settings.db.database_url_sync, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL test database is unavailable")
    else:
        async with db:
            await run_migrations_async()
            yield db
