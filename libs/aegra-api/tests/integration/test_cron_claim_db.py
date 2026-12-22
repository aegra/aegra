"""Cron claim behavior against PostgreSQL."""

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from aegra_api.core.orm import Assistant, Cron
from aegra_api.services.cron_service import CronService
from aegra_api.services.langgraph_service import LangGraphService
from aegra_api.settings import settings


@pytest.mark.asyncio
async def test_foreign_crons_do_not_fill_the_local_batch(
    db_maker: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings.cron, "CRON_TICK_BATCH_SIZE", 1)
    now = datetime(2000, 1, 1, tzinfo=UTC)
    user = str(uuid4())
    foreign = Assistant(name="foreign", graph_id=str(uuid4()), user_id=user)
    local = Assistant(name="local", graph_id=" ", user_id=user)
    graphs = Mock(spec=LangGraphService)
    graphs.list_graphs.return_value = {" ": "local.py", "moved": "other.py"}

    async with db_maker() as session:
        session.add_all([foreign, local])
        await session.flush()
        for assistant, age in [(foreign, 3), (foreign, 2), (local, 1)]:
            session.add(
                Cron(
                    assistant_id=assistant.assistant_id,
                    user_id=user,
                    schedule="* * * * *",
                    next_run_date=now - timedelta(minutes=age),
                )
            )
        await session.commit()

        scheduler = CronService(session, graphs)
        (claimed,) = await scheduler.get_due_crons(now)
        assert claimed.assistant_id == local.assistant_id
        assert claimed.claimed_until is not None and claimed.claimed_until > now
        assert await scheduler.get_due_crons(now) == []

        foreign.graph_id = "moved"
        await session.commit()
        (oldest,) = await scheduler.get_due_crons(now)
        assert oldest.next_run_date == now - timedelta(minutes=3)
