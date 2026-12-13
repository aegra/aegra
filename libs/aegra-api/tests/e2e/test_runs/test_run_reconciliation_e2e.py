"""End-to-end coverage for terminal run and thread reconciliation."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from aegra_api.core.active_runs import RunAttempt
from aegra_api.core.orm import Assistant as AssistantORM
from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.models.auth import User
from aegra_api.models.run_job import RunIdentity, RunJob
from aegra_api.services.lease_reaper import LeaseReaper
from aegra_api.services.run_status import finalize_run, start_run
from aegra_api.services.thread_state_service import ThreadValues
from aegra_api.services.worker_executor import WorkerExecutor, _acquire_and_load, _renew_lease, _requeue_drained_runs
from aegra_api.settings import settings
from tests.e2e._utils import elog

InterruptionEndpoint = Literal["cancel", "patch"]


@asynccontextmanager
async def _seed_run(
    *,
    run_status: str,
    thread_status: str,
    claimed_by: str | None = None,
    lease_expires_at: datetime | None = None,
    execution_params: dict[str, Any] | None = None,
    additional_run_status: str | None = None,
) -> AsyncIterator[tuple[str, str]]:
    engine = create_async_engine(settings.db.database_url)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    assistant_id = str(uuid4())
    thread_id = str(uuid4())
    run_id = str(uuid4())
    now = datetime.now(UTC)

    async with maker() as session:
        session.add(
            AssistantORM(
                assistant_id=assistant_id,
                name="Run reconciliation test",
                graph_id="stress_test",
                config={"test_id": assistant_id},
                context={},
                user_id="anonymous",
                metadata_dict={},
                version=1,
                created_at=now,
            )
        )
        await session.flush()
        session.add(
            ThreadORM(
                thread_id=thread_id,
                status=thread_status,
                user_id="anonymous",
                metadata_json={},
                created_at=now,
                updated_at=now,
            )
        )
        await session.flush()
        session.add(
            RunORM(
                run_id=run_id,
                thread_id=thread_id,
                assistant_id=assistant_id,
                status=run_status,
                input={},
                user_id="anonymous",
                execution_params=execution_params,
                claimed_by=claimed_by,
                lease_expires_at=lease_expires_at,
                created_at=now,
                updated_at=now,
            )
        )
        if additional_run_status is not None:
            session.add(
                RunORM(
                    run_id=str(uuid4()),
                    thread_id=thread_id,
                    assistant_id=assistant_id,
                    status=additional_run_status,
                    input={},
                    user_id="anonymous",
                    execution_params=None,
                    created_at=now,
                    updated_at=now,
                )
            )
        await session.commit()

    try:
        yield thread_id, run_id
    finally:
        async with maker() as session:
            await session.execute(delete(RunORM).where(RunORM.thread_id == thread_id))
            await session.execute(delete(ThreadORM).where(ThreadORM.thread_id == thread_id))
            await session.execute(delete(AssistantORM).where(AssistantORM.assistant_id == assistant_id))
            await session.commit()
        await engine.dispose()


async def _expire_lease(run_id: str) -> None:
    engine = create_async_engine(settings.db.database_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(
                update(RunORM)
                .where(RunORM.run_id == run_id)
                .values(lease_expires_at=datetime.now(UTC) - timedelta(minutes=1))
            )
    finally:
        await engine.dispose()


async def _request_interruption(
    client: httpx.AsyncClient,
    endpoint: InterruptionEndpoint,
    thread_id: str,
    run_id: str,
) -> httpx.Response:
    if endpoint == "cancel":
        return await client.post(f"/threads/{thread_id}/runs/{run_id}/cancel")
    return await client.patch(
        f"/threads/{thread_id}/runs/{run_id}",
        json={"run_id": run_id, "status": "interrupted"},
    )


async def _read_state(thread_id: str, run_id: str) -> tuple[RunORM, ThreadORM]:
    engine = create_async_engine(settings.db.database_url)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with maker() as session:
            run = await session.get(RunORM, run_id)
            thread = await session.get(ThreadORM, thread_id)
            assert run is not None
            assert thread is not None
            return run, thread
    finally:
        await engine.dispose()


async def _wait_for_end_event(
    thread_id: str,
    run_id: str,
    stream_started: asyncio.Event,
) -> str:
    timeout = httpx.Timeout(10.0, read=None)
    async with (
        httpx.AsyncClient(base_url=settings.app.SERVER_URL, timeout=timeout) as client,
        client.stream("GET", f"/threads/{thread_id}/runs/{run_id}/stream") as response,
    ):
        response.raise_for_status()
        stream_started.set()
        async for line in response.aiter_lines():
            if line.strip() == "event: end":
                return "end"
    return "closed"


@pytest.mark.e2e
@pytest.mark.prod_only
@pytest.mark.parametrize("endpoint", ["cancel", "patch"])
async def test_stale_owner_interruption_reconciles_run_thread_and_lease(
    endpoint: InterruptionEndpoint,
) -> None:
    expired = datetime.now(UTC) - timedelta(minutes=1)
    async with _seed_run(
        run_status="running",
        thread_status="busy",
        claimed_by="dead-worker",
        lease_expires_at=expired,
    ) as (thread_id, run_id):
        async with httpx.AsyncClient(base_url=settings.app.SERVER_URL, timeout=10.0) as client:
            response = await _request_interruption(client, endpoint, thread_id, run_id)

        response.raise_for_status()
        run, thread = await _read_state(thread_id, run_id)
        elog(
            "Stale-owner interruption state",
            {"endpoint": endpoint, "run_status": run.status, "thread_status": thread.status},
        )

        assert response.json()["status"] == "interrupted"
        assert run.status == "interrupted"
        assert run.claimed_by is None
        assert run.lease_expires_at is None
        assert thread.status == "idle"


@pytest.mark.e2e
@pytest.mark.prod_only
async def test_stale_owner_interruption_closes_existing_stream() -> None:
    # Expire the lease only right before the cancel: an expired lease seeded up front can be
    # recovered by the background reaper while the stream starts, and the cancel then misses.
    live = datetime.now(UTC) + timedelta(minutes=1)
    async with _seed_run(
        run_status="running",
        thread_status="busy",
        claimed_by="delayed-worker",
        lease_expires_at=live,
    ) as (thread_id, run_id):
        stream_started = asyncio.Event()
        stream_task = asyncio.create_task(_wait_for_end_event(thread_id, run_id, stream_started))
        await asyncio.wait_for(stream_started.wait(), timeout=5.0)
        await asyncio.sleep(0.25)
        await _expire_lease(run_id)

        async with httpx.AsyncClient(base_url=settings.app.SERVER_URL, timeout=10.0) as client:
            response = await client.post(f"/threads/{thread_id}/runs/{run_id}/cancel")

        response.raise_for_status()
        assert await asyncio.wait_for(stream_task, timeout=5.0) == "end"


@pytest.mark.e2e
@pytest.mark.prod_only
async def test_stale_worker_cannot_overwrite_reconciled_interruption() -> None:
    expired = datetime.now(UTC) - timedelta(minutes=1)
    async with _seed_run(
        run_status="running",
        thread_status="busy",
        claimed_by="delayed-worker",
        lease_expires_at=expired,
    ) as (thread_id, run_id):
        async with httpx.AsyncClient(base_url=settings.app.SERVER_URL, timeout=10.0) as client:
            response = await client.post(f"/threads/{thread_id}/runs/{run_id}/cancel")
        response.raise_for_status()

        engine = create_async_engine(settings.db.database_url)
        maker = async_sessionmaker(engine, expire_on_commit=False)
        try:
            with patch("aegra_api.services.run_status._get_session_maker", return_value=maker):
                finalized = await finalize_run(
                    run_id,
                    thread_id,
                    user_id="anonymous",
                    status="success",
                    thread_status="idle",
                    output={"late": True},
                    webhook_job=None,
                )
        finally:
            await engine.dispose()

        run, thread = await _read_state(thread_id, run_id)
        assert finalized is False
        assert run.status == "interrupted"
        assert run.output is None
        assert thread.status == "idle"


@pytest.mark.e2e
@pytest.mark.prod_only
async def test_worker_timeout_cannot_overwrite_reconciled_interruption() -> None:
    async with _seed_run(run_status="interrupted", thread_status="idle") as (thread_id, run_id):
        engine = create_async_engine(settings.db.database_url)
        maker = async_sessionmaker(engine, expire_on_commit=False)
        executor = WorkerExecutor()
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()

        async def slow_execution(_attempt: RunAttempt) -> None:
            await asyncio.sleep(60)

        try:
            with (
                patch.object(executor, "_execute_with_lease", side_effect=slow_execution),
                patch("aegra_api.services.worker_executor.settings") as mock_settings,
                patch("aegra_api.services.worker_executor._get_session_maker", return_value=maker),
                patch("aegra_api.services.run_status._get_session_maker", return_value=maker),
            ):
                mock_settings.worker.BG_JOB_TIMEOUT_SECS = 0.01
                await executor._execute_and_release(RunAttempt(run_id, "delayed-worker"), semaphore)
        finally:
            await engine.dispose()

        run, thread = await _read_state(thread_id, run_id)
        assert run.status == "interrupted"
        assert thread.status == "idle"


@pytest.mark.e2e
@pytest.mark.prod_only
@pytest.mark.parametrize("endpoint", ["cancel", "patch"])
async def test_interruption_does_not_overwrite_terminal_run(endpoint: InterruptionEndpoint) -> None:
    async with _seed_run(run_status="success", thread_status="idle") as (thread_id, run_id):
        async with httpx.AsyncClient(base_url=settings.app.SERVER_URL, timeout=10.0) as client:
            response = await _request_interruption(client, endpoint, thread_id, run_id)

        response.raise_for_status()
        run, thread = await _read_state(thread_id, run_id)
        elog(
            "Terminal interruption guard state",
            {"endpoint": endpoint, "run_status": run.status, "thread_status": thread.status},
        )

        assert response.json()["status"] == "success"
        assert run.status == "success"
        assert thread.status == "idle"


@pytest.mark.e2e
@pytest.mark.prod_only
@pytest.mark.parametrize("endpoint", ["cancel", "patch"])
async def test_interruption_keeps_thread_busy_when_another_run_is_active(
    endpoint: InterruptionEndpoint,
) -> None:
    async with _seed_run(
        run_status="pending",
        thread_status="busy",
        additional_run_status="running",
    ) as (thread_id, run_id):
        async with httpx.AsyncClient(base_url=settings.app.SERVER_URL, timeout=10.0) as client:
            response = await _request_interruption(client, endpoint, thread_id, run_id)

        response.raise_for_status()
        run, thread = await _read_state(thread_id, run_id)
        elog(
            "Concurrent-run interruption state",
            {"endpoint": endpoint, "run_status": run.status, "thread_status": thread.status},
        )

        assert response.json()["status"] == "interrupted"
        assert run.status == "interrupted"
        assert thread.status == "busy"


@pytest.mark.e2e
@pytest.mark.prod_only
async def test_retry_exhaustion_marks_run_and_thread_error() -> None:
    expired = datetime.now(UTC) - timedelta(minutes=1)
    async with _seed_run(
        run_status="running",
        thread_status="busy",
        claimed_by="dead-worker",
        lease_expires_at=expired,
        execution_params={"_retry_count": settings.worker.BG_JOB_MAX_RETRIES},
    ) as (thread_id, run_id):
        deadline = asyncio.get_running_loop().time() + settings.worker.REAPER_INTERVAL_SECONDS * 2 + 5
        while True:
            run, thread = await _read_state(thread_id, run_id)
            if run.status == "error" or asyncio.get_running_loop().time() >= deadline:
                break
            await asyncio.sleep(0.5)

        elog("Retry exhaustion state", {"run_status": run.status, "thread_status": thread.status})
        assert run.status == "error"
        assert run.claimed_by is None
        assert run.lease_expires_at is None
        assert thread.status == "error"


@pytest.mark.e2e
@pytest.mark.prod_only
@pytest.mark.parametrize("late_action", ["start", "renew", "success", "error", "interrupted"])
async def test_same_worker_reclaims_run_without_restoring_previous_authority(late_action: str) -> None:
    job = RunJob(
        identity=RunIdentity(run_id="seed", thread_id="seed", graph_id="stress_test"), user=User(identity="anonymous")
    )
    async with _seed_run(run_status="pending", thread_status="busy", execution_params=job.to_execution_params()) as (
        thread_id,
        run_id,
    ):
        engine = create_async_engine(settings.db.database_url)
        maker = async_sessionmaker(engine, expire_on_commit=False)
        first = RunAttempt(run_id, "worker")
        second = RunAttempt(run_id, "worker")
        try:
            with (
                patch("aegra_api.services.worker_executor._get_session_maker", return_value=maker),
                patch("aegra_api.services.lease_reaper._get_session_maker", return_value=maker),
                patch("aegra_api.services.run_status._get_session_maker", return_value=maker),
            ):
                assert await _acquire_and_load(first) is not None
                await _expire_lease(run_id)
                assert await _renew_lease(first, 30)
                assert await LeaseReaper._recover_crashed_runs([run_id]) == ([], [])
                await _expire_lease(run_id)
                assert await LeaseReaper._recover_crashed_runs([run_id]) == ([run_id], [])
                if late_action == "start":
                    assert not await start_run(run_id, user_id="anonymous", attempt=first)
                assert (await _read_state(thread_id, run_id))[0].status == "pending"

                assert await _acquire_and_load(second) is not None
                assert first.claim_id != second.claim_id
                duplicate = RunAttempt(run_id, "worker")
                assert await _acquire_and_load(duplicate) is None
                with patch(
                    "aegra_api.services.lease_reaper.redis_manager.get_client", return_value=AsyncMock()
                ) as redis:
                    await _requeue_drained_runs([first, duplicate])
                    redis.return_value.rpush.assert_not_awaited()
                if late_action == "renew":
                    assert not await _renew_lease(first, 30)
                elif late_action != "start":
                    assert not await finalize_run(
                        run_id,
                        thread_id,
                        user_id="anonymous",
                        attempt=first,
                        status=late_action,
                        thread_status="error",
                        thread_values=ThreadValues(
                            values={"stale": True}, interrupts={"task": [{"value": "stale"}]}, checkpoint_id="cp-2"
                        ),
                        webhook_job=None,
                    )
                assert first.lost
                run, thread = await _read_state(thread_id, run_id)
                assert (run.claimed_by, run.status, thread.status) == (second.claim_id, "running", "busy")
                assert (thread.values_json, thread.interrupts_json, thread.values_checkpoint_id) == (None, {}, None)
                await _expire_lease(run_id)
                assert await finalize_run(
                    run_id,
                    thread_id,
                    user_id="anonymous",
                    attempt=second,
                    status="success",
                    thread_status="idle",
                    output={"winner": 2},
                    thread_values=ThreadValues(values={"winner": 2}, interrupts={}, checkpoint_id="cp-1"),
                    webhook_job=None,
                )
                run, thread = await _read_state(thread_id, run_id)
                assert (thread.values_json, thread.interrupts_json, thread.values_checkpoint_id) == (
                    {"winner": 2},
                    {},
                    "cp-1",
                )
                assert (run.claimed_by, run.lease_expires_at, run.output, thread.status) == (
                    None,
                    None,
                    {"winner": 2},
                    "idle",
                )
        finally:
            await engine.dispose()
