"""Worker routing against PostgreSQL JSONB and lease predicates."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.core.redis_manager import redis_manager
from aegra_api.services.langgraph_service import get_langgraph_service
from aegra_api.services.lease_reaper import LeaseReaper
from aegra_api.services.streaming_service import streaming_service
from aegra_api.services.worker_executor import WorkerExecutor, _push_back, _requeue_drained_runs
from aegra_api.settings import settings


@pytest.mark.asyncio
async def test_fallback_recovery_and_shutdown_skip_older_foreign_run(
    db_maker: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    signal_error = AsyncMock()
    monkeypatch.setattr(streaming_service, "signal_run_error", signal_error)
    queue = AsyncMock()
    queue.lrange.return_value = []
    monkeypatch.setattr(get_langgraph_service(), "list_graphs", lambda: {"123": "graph.py"})
    monkeypatch.setattr(redis_manager, "get_client", lambda: queue)
    monkeypatch.setattr(settings.worker, "STUCK_PENDING_THRESHOLD_SECONDS", 0)
    now = datetime.now(UTC)
    async with db_maker() as session:
        # Shadow tables keep the reaper from touching real rows in a developer's database.
        await session.execute(text("CREATE TEMP TABLE runs (LIKE public.runs INCLUDING ALL) ON COMMIT DROP"))
        await session.execute(text("CREATE TEMP TABLE thread (LIKE public.thread INCLUDING ALL) ON COMMIT DROP"))
        for run_id, graph, age in [("foreign", "other", 3), ("bad", 123, 2), ("local", "123", 1)]:
            session.add(ThreadORM(thread_id=run_id, status="busy", user_id="worker-test"))
            run = RunORM(
                run_id=run_id,
                thread_id=run_id,
                user_id="worker-test",
                execution_params={"graph_id": graph},
                created_at=now - timedelta(minutes=age),
            )
            if run_id == "bad":
                run.status = "running"
                run.claimed_by = "dead-worker"
                run.lease_expires_at = now - timedelta(seconds=1)
            session.add(run)
        await session.commit()

    assert await WorkerExecutor._poll_postgres() == "local"
    await LeaseReaper()._reap()
    queue.rpush.assert_awaited_once_with(settings.worker.WORKER_QUEUE_KEY, "local")
    async with db_maker() as session:
        failed = await session.get(RunORM, "bad")
        thread = await session.get(ThreadORM, "bad")
        assert failed is not None and failed.status == "error"
        assert failed.claimed_by is None and failed.lease_expires_at is None
        assert thread is not None and thread.status == "error"
        signal_error.assert_awaited_once_with("bad", failed.error_message)

    queue.rpush.reset_mock()
    await _push_back("foreign")
    await _requeue_drained_runs(["foreign", "local"])
    queue.rpush.assert_awaited_once_with(settings.worker.WORKER_QUEUE_KEY, "local")
