"""End-to-end coverage for terminal run and thread reconciliation."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from redis.asyncio import Redis
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from aegra_api.core.orm import Assistant as AssistantORM
from aegra_api.core.orm import Run as RunORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.services.langgraph_service import get_langgraph_service
from aegra_api.services.run_status import finalize_run
from aegra_api.services.worker_executor import WorkerExecutor
from aegra_api.settings import settings
from tests.e2e._utils import elog, get_e2e_client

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
    # Keep the reaper out of the race so only the interruption request can reconcile the expired lease.
    expired = datetime.now(UTC) - timedelta(minutes=1)
    async with _seed_run(
        run_status="running",
        thread_status="busy",
        claimed_by="dead-worker",
        lease_expires_at=expired,
        execution_params={"graph_id": "other_deployment"},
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
        execution_params={"graph_id": "other_deployment"},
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
        execution_params={"graph_id": "other_deployment"},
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
    async with _seed_run(
        run_status="interrupted", thread_status="idle", execution_params={"graph_id": "stress_test"}
    ) as (thread_id, run_id):
        engine = create_async_engine(settings.db.database_url)
        maker = async_sessionmaker(engine, expire_on_commit=False)
        executor = WorkerExecutor()
        semaphore = asyncio.Semaphore(1)
        await semaphore.acquire()

        async def slow_execution(_run_id: str, _worker_name: str) -> None:
            await asyncio.sleep(60)

        try:
            with (
                patch.object(get_langgraph_service(), "list_graphs", return_value={"stress_test": "graph.py"}),
                patch.object(executor, "_execute_with_lease", side_effect=slow_execution),
                patch("aegra_api.services.worker_executor.settings") as mock_settings,
                patch("aegra_api.services.worker_executor._get_session_maker", return_value=maker),
                patch("aegra_api.services.run_status._get_session_maker", return_value=maker),
            ):
                mock_settings.worker.BG_JOB_TIMEOUT_SECS = 0.01
                await executor._execute_and_release(run_id, "delayed-worker", semaphore)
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
    retries = {"_retry_count": settings.worker.BG_JOB_MAX_RETRIES}
    async with (
        _seed_run(
            run_status="running",
            thread_status="busy",
            claimed_by="other-worker",
            lease_expires_at=expired,
            execution_params={"graph_id": "other_deployment", **retries},
        ) as foreign,
        _seed_run(
            run_status="running",
            thread_status="busy",
            claimed_by="dead-worker",
            lease_expires_at=expired,
            execution_params={"graph_id": "stress_test", **retries},
        ) as (thread_id, run_id),
    ):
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

        other_run, other_thread = await _read_state(*foreign)
        elog("Foreign lease after local retry exhaustion", {"run_id": other_run.run_id, "status": other_run.status})
        assert other_run.status == "running"
        assert other_run.claimed_by == "other-worker"
        assert other_run.lease_expires_at == expired
        assert other_run.execution_params == {"graph_id": "other_deployment", **retries}
        assert other_thread.status == "busy"


@pytest.mark.e2e
@pytest.mark.prod_only
async def test_worker_discards_misplaced_run_even_when_assistant_is_local() -> None:
    params = {"graph_id": "other_deployment"}
    async with _seed_run(run_status="pending", thread_status="busy", execution_params=params) as (thread_id, run_id):
        async with Redis.from_url(settings.redis.REDIS_URL, decode_responses=True) as queue:
            await queue.execute_command("RPUSH", settings.worker.WORKER_QUEUE_KEY, run_id)
            async with asyncio.timeout(15):
                result = await get_e2e_client().runs.wait(thread_id=None, assistant_id="stress_test", input={})
            assert result["step_count"] == 2
            assert await queue.execute_command("LPOS", settings.worker.WORKER_QUEUE_KEY, run_id) is None

        run, thread = await _read_state(thread_id, run_id)
        elog("Misplaced delivery", {"run_id": run_id, "status": run.status})
        assert run.status == "pending"
        assert run.claimed_by is None
        assert run.execution_params == params
        assert thread.status == "busy"


@pytest.mark.e2e
@pytest.mark.prod_only
@pytest.mark.parametrize("params", [None, {}, {"graph_id": None}, {"graph_id": 123}])
async def test_worker_fails_run_and_thread_for_invalid_graph_id(params: dict[str, Any] | None) -> None:
    async with _seed_run(run_status="pending", thread_status="busy", execution_params=params) as (thread_id, run_id):
        async with (
            asyncio.timeout(10),
            Redis.from_url(settings.redis.REDIS_URL, decode_responses=True) as queue,
            httpx.AsyncClient() as client,
            client.stream("GET", f"{settings.app.SERVER_URL}/threads/{thread_id}/runs/{run_id}/stream") as response,
        ):
            response.raise_for_status()
            # HTTP headers can arrive before the server subscribes to the run channel.
            while not await queue.pubsub_channels(f"{settings.redis.REDIS_CHANNEL_PREFIX}{run_id}"):
                await asyncio.sleep(0.05)
            await queue.execute_command("RPUSH", settings.worker.WORKER_QUEUE_KEY, run_id)
            events = [line async for line in response.aiter_lines() if line.startswith("event:")]
            assert events == ["event: error", "event: end"]

        run, thread = await _read_state(thread_id, run_id)
        elog("Invalid graph delivery", {"run_id": run_id, "status": run.status})
        assert run.status == "error"
        assert run.error_message and "graph_id" in run.error_message
        assert run.claimed_by is None
        assert run.lease_expires_at is None
        assert thread.status == "error"
