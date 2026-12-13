"""Exercise both orders of worker writes and recovery on independent PostgreSQL sessions."""

import asyncio
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import START, StateGraph
from langgraph.pregel import Pregel
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from aegra_api.core.active_runs import RunAttempt
from aegra_api.core.database import db_manager
from aegra_api.models.auth import User
from aegra_api.services.graph_factory import classify_factory, clear_factory_registry
from aegra_api.services.langgraph_service import LangGraphService
from aegra_api.services.worker_checkpointer import WorkerCheckpointer
from aegra_api.settings import settings


class PausedSerializer(JsonPlusSerializer):
    """Pause after taking the lock without changing the saver's transaction boundaries."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def dumps_typed(self, obj: Any) -> tuple[str, bytes]:
        self.entered.set()
        assert self.release.wait(timeout=10)
        return super().dumps_typed(obj)


@dataclass
class Claim:
    attempt: RunAttempt
    thread_id: str
    db: psycopg.AsyncConnection
    pool: AsyncConnectionPool[psycopg.AsyncConnection[DictRow]]

    @property
    def config(self) -> RunnableConfig:
        return {"configurable": {"thread_id": self.thread_id, "checkpoint_ns": "", "checkpoint_id": "parent"}}

    def saver(self, serde: JsonPlusSerializer | None = None) -> WorkerCheckpointer:
        return WorkerCheckpointer(AsyncPostgresSaver(self.pool, serde=serde), self.attempt, "owner")

    async def revoke(self) -> None:
        cursor = await self.db.execute(
            "UPDATE runs SET status = 'pending', claimed_by = NULL, lease_expires_at = NULL "
            "WHERE run_id = %s AND status = 'running' AND lease_expires_at < now()",
            (self.attempt.run_id,),
        )
        assert cursor.rowcount == 1


@pytest.fixture
async def claim(worker_db: psycopg.AsyncConnection) -> AsyncIterator[Claim]:
    db = worker_db
    thread_id = str(uuid4())
    attempt = RunAttempt(str(uuid4()), "worker")
    async with AsyncConnectionPool[psycopg.AsyncConnection[DictRow]](
        settings.db.database_url_sync,
        min_size=1,
        max_size=1,
        kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": None},
        open=False,
    ) as pool:
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
        await db.execute("INSERT INTO thread (thread_id, user_id) VALUES (%s, 'owner')", (thread_id,))
        try:
            await db.execute(
                "INSERT INTO runs (run_id, thread_id, user_id, status, claimed_by, lease_expires_at) "
                "VALUES (%s, %s, 'owner', 'running', %s, now() - interval '1 second')",
                (attempt.run_id, thread_id, attempt.claim_id),
            )
            yield Claim(attempt, thread_id, db, pool)
        finally:
            await db.execute("DELETE FROM thread WHERE thread_id = %s", (thread_id,))
            await saver.adelete_thread(thread_id)


@pytest.mark.parametrize(("admin_ms", "lease_seconds"), [(0, 1), (60000, 1), (500, 10)])
async def test_recovery_after_paused_writer_hits_shorter_idle_limit(
    claim: Claim, monkeypatch: pytest.MonkeyPatch, admin_ms: int, lease_seconds: int
) -> None:
    monkeypatch.setattr(settings.worker, "LEASE_DURATION_SECONDS", lease_seconds)
    async with claim.pool.connection() as conn:
        await conn.execute("SELECT set_config('idle_in_transaction_session_timeout', %s, false)", (str(admin_ms),))
    pause = PausedSerializer()
    writer = asyncio.create_task(claim.saver(pause).aput_writes(claim.config, [("value", 1)], "task"))
    try:
        assert await asyncio.to_thread(pause.entered.wait, 2)
        locked = await claim.db.execute(
            "SELECT 1 FROM runs WHERE run_id = %s FOR UPDATE SKIP LOCKED", (claim.attempt.run_id,)
        )
        assert await locked.fetchone() is None
        async with asyncio.timeout(3):
            await claim.revoke()
    finally:
        pause.release.set()
        result = await asyncio.gather(writer, return_exceptions=True)
    assert isinstance(result[0], psycopg.Error)
    assert not await (
        await claim.db.execute("SELECT 1 FROM checkpoint_writes WHERE thread_id = %s", (claim.thread_id,))
    ).fetchall()
    async with claim.pool.connection() as conn:
        assert await (await conn.execute("SELECT 1 AS ok")).fetchone() == {"ok": 1}


async def _write(saver: WorkerCheckpointer, config: RunnableConfig, operation: str) -> None:
    if operation == "pending":
        await saver.aput_writes(config, [("payload", [1])], "task", "path")
        return
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"payload": [1]}
    checkpoint["channel_versions"] = {"payload": "v1"}
    await saver.aput(config, checkpoint, {}, checkpoint["channel_versions"])


async def _counts(claim: Claim) -> tuple[int, int, int]:
    cursor = await claim.db.execute(
        """
        SELECT
            (SELECT count(*) FROM checkpoints WHERE thread_id = %s),
            (SELECT count(*) FROM checkpoint_blobs WHERE thread_id = %s),
            (SELECT count(*) FROM checkpoint_writes WHERE thread_id = %s)
        """,
        (claim.thread_id,) * 3,
    )
    row = await cursor.fetchone()
    assert row
    return row


@pytest.mark.parametrize("operation", ["checkpoint", "pending"])
async def test_writer_holds_shared_lock_until_commit_and_restores_pool_settings(claim: Claim, operation: str) -> None:
    pause = PausedSerializer()
    async with claim.pool.connection() as conn:
        pid = conn.info.backend_pid
        await conn.execute("SET idle_in_transaction_session_timeout = '1h'")
    writer = asyncio.create_task(_write(claim.saver(pause), claim.config, operation))
    try:
        assert await asyncio.to_thread(pause.entered.wait, 2)
        await claim.db.execute("SELECT 1 FROM runs WHERE run_id = %s FOR SHARE NOWAIT", (claim.attempt.run_id,))
        with pytest.raises(psycopg.errors.LockNotAvailable):
            await claim.db.execute("SELECT 1 FROM runs WHERE run_id = %s FOR UPDATE NOWAIT", (claim.attempt.run_id,))
    finally:
        pause.release.set()
        await writer

    await claim.revoke()
    assert await _counts(claim) == ((1, 1, 0) if operation == "checkpoint" else (0, 0, 1))
    async with claim.pool.connection() as conn:
        assert conn.info.backend_pid == pid
        cursor = await conn.execute("SHOW idle_in_transaction_session_timeout")
        assert await cursor.fetchone() == {"idle_in_transaction_session_timeout": "1h"}


@pytest.mark.parametrize("operation", ["checkpoint", "pending"])
async def test_revocation_commits_while_old_writer_waits_for_lock(claim: Claim, operation: str) -> None:
    async with claim.pool.connection() as conn:
        writer_pid = conn.info.backend_pid
    async with claim.db.transaction():
        await claim.revoke()
        writer = asyncio.create_task(_write(claim.saver(), claim.config, operation))
        async with asyncio.timeout(3):
            while True:
                blocked = await claim.db.execute("SELECT pg_backend_pid() = ANY(pg_blocking_pids(%s))", (writer_pid,))
                if await blocked.fetchone() == (True,):
                    break
                assert not writer.done()
                await asyncio.sleep(0.01)

    with pytest.raises(RuntimeError, match="lost the run claim"):
        await writer
    assert claim.attempt.lost
    assert await _counts(claim) == (0, 0, 0)


@pytest.mark.parametrize("operation", ["checkpoint", "pending"])
async def test_failed_batch_leaves_no_partial_writes_or_blobs(claim: Claim, operation: str) -> None:
    saver = claim.saver()
    with pytest.raises(psycopg.DataError):
        if operation == "checkpoint":
            checkpoint = empty_checkpoint()
            checkpoint["channel_values"] = {"payload": [1], "invalid": float("nan")}
            checkpoint["channel_versions"] = {"payload": "v1"}
            await saver.aput(claim.config, checkpoint, {}, checkpoint["channel_versions"])
        else:
            await saver.aput_writes(claim.config, [("payload", 1), ("invalid\0channel", 2)], "task")
    assert not claim.attempt.lost
    assert await _counts(claim) == (0, 0, 0)
    await claim.revoke()


@pytest.mark.parametrize("factory", [False, True], ids=["static", "factory"])
async def test_background_rejection_stops_only_old_attempt_after_same_worker_reclaims(
    claim: Claim, monkeypatch: pytest.MonkeyPatch, factory: bool
) -> None:
    original = claim.attempt
    replacement = RunAttempt(original.run_id, original.worker_name)

    @dataclass
    class State:
        value: str

    config = RunnableConfig(configurable={"thread_id": claim.thread_id})
    user = User(identity="owner")
    entered = asyncio.Event()

    async def step(state: State) -> State:
        if state.value == "original":
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                raise ValueError("concurrent failure") from None
        return state

    builder = StateGraph(State)
    builder.add_node("step", step)
    builder.add_edge(START, "step")
    shared = builder.compile().with_config(metadata={"graph": "shared"})

    def build(config: dict[str, Any]) -> Pregel:
        return shared

    service = LangGraphService()
    service._graph_registry["shared"] = {"file_path": "test.py", "export_name": "graph"}
    if factory:
        classify_factory(build, "shared")
        service._graph_factories["shared"] = build
    else:
        service._base_graph_cache["shared"] = shared
    monkeypatch.setattr(db_manager, "get_checkpointer", lambda: AsyncPostgresSaver(claim.pool))
    monkeypatch.setattr(db_manager, "get_store", lambda: None)
    try:
        async with (
            asyncio.timeout(5),
            service.get_graph("shared", user=user, attempt=original) as old,
            service.get_graph("shared", user=user, attempt=replacement) as new,
        ):

            async def start_original() -> None:
                await old.ainvoke({"value": "original"}, config, durability="sync")

            original.job_task = asyncio.create_task(start_original())
            await entered.wait()
            await claim.revoke()
            await claim.db.execute(
                "UPDATE runs SET status = 'running', claimed_by = %s WHERE run_id = %s",
                (replacement.claim_id, replacement.run_id),
            )
            ready = asyncio.Event()

            async def finish_replacement() -> None:
                await ready.wait()
                await new.ainvoke({"value": "replacement"}, config, durability="sync")

            replacement.job_task = asyncio.create_task(finish_replacement())
            before = await _counts(claim)
            assert isinstance(old.checkpointer, AsyncPostgresSaver)
            background = asyncio.create_task(old.checkpointer.aput_writes(claim.config, [("value", 1)], "late"))
            with pytest.raises(RuntimeError, match="lost the run claim"):
                await background
            with pytest.raises(ValueError, match="concurrent failure"):
                await original.job_task
            assert original.lost and not replacement.lost
            assert await _counts(claim) == before
            assert not replacement.job_task.done()
            ready.set()
            await replacement.job_task
            assert (await new.aget_state(config)).values == {"value": "replacement"}
            assert shared.checkpointer is None
            assert shared.config and shared.config["metadata"] == {"graph": "shared"}
    finally:
        clear_factory_registry("shared")
        for task in (original.job_task, replacement.job_task):
            if task and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
