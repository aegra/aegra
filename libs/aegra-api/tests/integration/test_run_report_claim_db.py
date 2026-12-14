"""Terminal updates name the worker claim they displaced, so a local executor still sends its run's webhook.

RETURNING shows a row's new values, so only a real PostgreSQL proves the old claim comes back.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import psycopg
import pytest
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegra_api.core.active_runs import RunAttempt
from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.models.auth import User
from aegra_api.models.run_job import RunBehavior, RunIdentity, RunJob
from aegra_api.services import webhook_delivery
from aegra_api.services.run_executor import _GraphResult, execute_run
from aegra_api.services.run_status import finalize_run, interrupt_run_before_delete, interrupt_unowned_run
from aegra_api.settings import settings

_USER_ID = "run-report-claim-test-user"

Maker = async_sessionmaker[AsyncSession]


@pytest.fixture
async def maker(worker_db: psycopg.AsyncConnection) -> AsyncIterator[Maker]:
    engine = create_async_engine(settings.db.database_url)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)
    try:
        yield session_maker
    finally:
        async with session_maker() as cleanup:
            await cleanup.execute(delete(ThreadORM).where(ThreadORM.user_id == _USER_ID))
            await cleanup.commit()
        await engine.dispose()


async def _seed_running(
    maker: Maker, *, claimed_by: str | None, lease_expired: bool = False, run_id: str | None = None
) -> tuple[str, str]:
    run_id, thread_id = run_id or str(uuid4()), f"run-report-{uuid4()}"
    lease = datetime.now(UTC) + (timedelta(seconds=-1) if lease_expired else timedelta(minutes=5))
    async with maker() as session:
        session.add(ThreadORM(thread_id=thread_id, status="busy", metadata_json={}, user_id=_USER_ID))
        await session.flush()
        session.add(
            RunORM(
                run_id=run_id,
                thread_id=thread_id,
                status="running",
                user_id=_USER_ID,
                claimed_by=claimed_by,
                lease_expires_at=lease if claimed_by else None,
            )
        )
        await session.commit()
    return run_id, thread_id


@pytest.mark.asyncio
async def test_force_finalize_reports_the_claim_it_displaced(maker: Maker) -> None:
    run_id, thread_id = await _seed_running(maker, claimed_by="claim-live")

    with (
        patch("aegra_api.services.run_status._get_session_maker", return_value=maker),
        patch("aegra_api.services.run_status.report_run") as report,
    ):
        finalized = await finalize_run(
            run_id,
            thread_id,
            user_id=_USER_ID,
            status="interrupted",
            thread_status="idle",
            webhook_job=MagicMock(),
        )

    assert finalized is True
    assert report.call_args.kwargs == {"run_id": run_id, "claim_id": "claim-live"}
    async with maker() as session:
        assert await session.scalar(select(RunORM.claimed_by).where(RunORM.run_id == run_id)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("claimed_by", ["claim-expired", None])
async def test_interrupting_an_unowned_run_reports_the_claim_it_displaced(maker: Maker, claimed_by: str | None) -> None:
    run_id, thread_id = await _seed_running(maker, claimed_by=claimed_by, lease_expired=True)

    with patch("aegra_api.services.run_status.report_run") as report:
        async with maker() as session:
            interrupted = await interrupt_unowned_run(
                session, run_id, thread_id, user_id=_USER_ID, webhook_job=MagicMock()
            )

    assert interrupted is True
    assert report.call_args.kwargs == {"run_id": run_id, "claim_id": claimed_by}


@pytest.mark.asyncio
async def test_interrupt_leaves_a_live_claim_alone(maker: Maker) -> None:
    run_id, thread_id = await _seed_running(maker, claimed_by="claim-live")

    with patch("aegra_api.services.run_status.report_run") as report:
        async with maker() as session:
            interrupted = await interrupt_unowned_run(
                session, run_id, thread_id, user_id=_USER_ID, webhook_job=MagicMock()
            )

    assert interrupted is False
    report.assert_not_called()


@pytest.mark.asyncio
async def test_force_delete_of_a_local_worker_run_reports_once_with_what_it_streamed(maker: Maker) -> None:
    # The API deletes the run while this process's worker executes it; only the worker knows the values.
    attempt = RunAttempt(str(uuid4()), "worker")
    run_id, thread_id = await _seed_running(maker, claimed_by=attempt.claim_id, run_id=attempt.run_id)
    job = RunJob(
        identity=RunIdentity(run_id=run_id, thread_id=thread_id, graph_id="graph"),
        user=User(identity=_USER_ID),
        behavior=RunBehavior(webhook="https://hooks.example.com/runs"),
    )
    async with maker() as session:
        await session.execute(
            update(RunORM).where(RunORM.run_id == run_id).values(execution_params=job.to_execution_params())
        )
        await session.commit()

    async def stream_then_force_delete(
        _job: RunJob, result: _GraphResult, *, attempt: RunAttempt | None = None
    ) -> _GraphResult:
        result.state = {"count": 1}
        async with maker() as session:
            run = await session.get(RunORM, run_id)
        assert run is not None
        await interrupt_run_before_delete(run)
        raise asyncio.CancelledError

    with (
        patch("aegra_api.services.run_status._get_session_maker", return_value=maker),
        patch("aegra_api.services.run_status.notify_run_completed", new_callable=AsyncMock),
        patch("aegra_api.services.run_executor._stream_graph", stream_then_force_delete),
        patch.object(webhook_delivery, "notify_run_finished") as notify,
        contextlib.suppress(asyncio.CancelledError),
    ):
        await execute_run(job, attempt=attempt)

    notify.assert_called_once()
    sent_job, outcome = notify.call_args.args
    assert sent_job is job
    assert outcome.status == "interrupted"
    assert outcome.values == {"count": 1}
    assert outcome.run_started_at is not None
    assert attempt.lost
