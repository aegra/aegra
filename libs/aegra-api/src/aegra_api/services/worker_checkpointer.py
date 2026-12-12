"""Serialize checkpoint writes against worker handoff on the run row."""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointMetadata
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool

from aegra_api.core.active_runs import RunAttempt
from aegra_api.settings import settings


class WorkerCheckpointer(AsyncPostgresSaver):
    """Per-attempt saver. Reads and versioning retain the PostgreSQL saver's behavior."""

    def __init__(self, saver: AsyncPostgresSaver, attempt: RunAttempt, user_id: str) -> None:
        if not isinstance(saver.conn, AsyncConnectionPool):
            raise RuntimeError("Worker checkpointing requires a PostgreSQL connection pool")
        super().__init__(conn=saver.conn, serde=saver.serde)
        self._pool = saver.conn
        self._attempt = attempt
        self._user_id = user_id

    @asynccontextmanager
    async def _write_saver(self, config: RunnableConfig) -> AsyncIterator[AsyncPostgresSaver]:
        attempt = self._attempt
        thread_id = config["configurable"]["thread_id"]
        async with self._pool.connection() as conn, conn.transaction():
            # Zero disables the administrator's idle limit. Keep any shorter limit and
            # scope the change to this transaction so the next pool borrower is unaffected.
            cursor = await conn.execute(
                """
                SELECT set_config('idle_in_transaction_session_timeout', LEAST(
                    %s,
                    NULLIF((extract(epoch FROM current_setting('idle_in_transaction_session_timeout')::interval)
                            * 1000)::bigint, 0)
                )::text, true)
                FROM runs WHERE run_id = %s AND thread_id = %s AND user_id = %s
                    AND claimed_by = %s AND status = 'running'
                FOR SHARE
                """,
                (
                    settings.worker.LEASE_DURATION_SECONDS * 1000,
                    attempt.run_id,
                    thread_id,
                    self._user_id,
                    attempt.claim_id,
                ),
            )
            if await cursor.fetchone() is None or attempt.lost:
                # The graph may never observe an error from a background write.
                attempt.lose_claim()
                raise RuntimeError("Worker lost the run claim before checkpoint persistence")
            yield AsyncPostgresSaver(conn=conn, serde=self.serde)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        async with self._write_saver(config) as saver:
            return await saver.aput(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        async with self._write_saver(config) as saver:
            await saver.aput_writes(config, writes, task_id, task_path)
