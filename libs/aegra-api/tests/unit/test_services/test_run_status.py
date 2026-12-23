"""Unit tests for run_status service."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from redis import RedisError
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import DBAPIError

from aegra_api.core.orm import Run as RunORM
from aegra_api.models.auth import User
from aegra_api.models.run_job import RunBehavior, RunIdentity, RunJob
from aegra_api.services.run_status import (
    INTERRUPT_REQUESTED_KEY,
    RUNS_ON_PAUSE_KEY,
    _safe_serialize,
    drop_queued_runs,
    finalize_overdue_preemptions,
    finalize_run,
    interrupt_requested,
    interrupt_requested_expr,
    interrupt_run_before_delete,
    interrupt_unowned_run,
    is_run_finished,
    mark_interrupt_requested,
    may_start_on_thread,
    set_thread_status,
    set_thread_status_if_no_active_runs,
    set_thread_values,
    stamp_interrupt_requested,
    start_run,
    store_thread_values,
    stranded_queues_stmt,
)
from aegra_api.services.thread_state_service import ThreadValues
from aegra_api.settings import settings


@pytest.fixture(autouse=True)
def _no_queue_dispatch(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """finalize_run dispatches the thread's queued runs afterwards; keep that off the database here."""
    mock = AsyncMock()
    monkeypatch.setattr("aegra_api.services.run_status.dispatch_next_queued_run", mock)
    return mock


def _make_mock_session() -> AsyncMock:
    """Create a mock async session with execute and commit."""
    session = AsyncMock()
    session.execute = AsyncMock()
    session.commit = AsyncMock()
    # interrupt_unowned_run wraps its lock+CAS in a SAVEPOINT; `await session.begin_nested()`
    # must hand back something whose commit()/rollback() are awaitable.
    session.begin_nested = AsyncMock(return_value=AsyncMock())
    return session


def _make_mock_session_maker(session: AsyncMock) -> MagicMock:
    """Wrap a mock session in a context-manager-returning maker."""
    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=False)
    maker = MagicMock(return_value=ctx)
    return maker


class TestStartRun:
    @pytest.mark.asyncio
    async def test_starts_active_run(self) -> None:
        session = _make_mock_session()
        result = MagicMock()
        result.scalar_one_or_none.return_value = "run-1"
        session.execute = AsyncMock(return_value=result)

        with patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)):
            started = await start_run("run-1", user_id="user-1")

        assert started is True
        statement = session.execute.await_args.args[0]
        compiled = statement.compile()
        assert "runs.user_id" in str(compiled)
        assert "user-1" in compiled.params.values()
        session.commit.assert_awaited_once()
        session.rollback.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_pre_empted_run_does_not_start(self) -> None:
        # Pre-empted between its claim and its start: it must not execute, its executor ends it instead.
        session = _make_mock_session()
        result = MagicMock()
        result.scalar_one_or_none.return_value = None
        session.execute = AsyncMock(return_value=result)

        with patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)):
            await start_run("run-1", user_id="user-1")

        sql = str(session.execute.await_args.args[0].compile(dialect=postgresql.dialect()))
        assert "(runs.execution_params ->> %(execution_params_1)s) IS NULL" in sql

    @pytest.mark.asyncio
    async def test_a_worker_starts_only_a_run_it_still_holds(self) -> None:
        session = _make_mock_session()
        result = MagicMock()
        result.scalar_one_or_none.return_value = None
        session.execute = AsyncMock(return_value=result)

        with patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)):
            await start_run("run-1", user_id="user-1")
            await start_run("run-1", user_id="user-1", owner="worker-a")

        dev, worker = (call.args[0].compile(dialect=postgresql.dialect()) for call in session.execute.await_args_list)
        assert "claimed_by" not in str(dev)
        assert "runs.claimed_by = %(claimed_by_1)s" in str(worker)
        assert worker.params["claimed_by_1"] == "worker-a"

    @pytest.mark.asyncio
    async def test_does_not_revive_terminal_run(self) -> None:
        session = _make_mock_session()
        result = MagicMock()
        result.scalar_one_or_none.return_value = None
        session.execute = AsyncMock(return_value=result)

        with patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)):
            started = await start_run("run-1", user_id="user-1")

        assert started is False
        session.commit.assert_not_awaited()
        session.rollback.assert_awaited_once()


class TestIsRunFinished:
    @pytest.mark.parametrize(
        ("status", "finished"),
        [
            ("success", True),
            ("error", True),
            ("interrupted", True),
            ("timeout", True),
            (None, True),  # the row is gone
            ("pending", False),
            ("running", False),
            ("queued", False),  # parked: not started yet, not finished
        ],
    )
    @pytest.mark.asyncio
    async def test_open_states_are_not_finished(self, status: str | None, finished: bool) -> None:
        with patch("aegra_api.services.run_status.get_run_status", new_callable=AsyncMock, return_value=status):
            assert await is_run_finished("run-1") is finished


class TestFinalizeRun:
    @pytest.mark.asyncio
    async def test_finalizes_only_an_active_run(self) -> None:
        session = _make_mock_session()
        result = MagicMock()
        result.scalar_one_or_none.return_value = "run-1"
        session.execute = AsyncMock(return_value=result)

        with (
            patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)),
            patch(
                "aegra_api.services.run_status.set_thread_status_if_no_active_runs",
                new_callable=AsyncMock,
            ) as mock_set_thread,
        ):
            finalized = await finalize_run(
                "run-1",
                "thread-1",
                user_id="user-1",
                status="success",
                thread_status="idle",
                webhook_job=None,
            )

        assert finalized is True
        statement = session.execute.await_args.args[0]
        compiled = statement.compile()
        assert "runs.user_id" in str(compiled)
        assert "user-1" in compiled.params.values()
        mock_set_thread.assert_awaited_once_with(session, ["thread-1"], "idle", user_id="user-1")
        session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_late_worker_cannot_end_a_run_another_worker_holds(self) -> None:
        # Its lease lapsed and the reaper handed the run to another worker: the late write must not
        # overwrite that worker's run nor free the thread under it. Unclaimed still counts as its own.
        session = _make_mock_session()
        result = MagicMock()
        result.scalar_one_or_none.return_value = None
        session.execute = AsyncMock(return_value=result)

        with patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)):
            for owner in (None, "worker-a"):
                await finalize_run(
                    "run-1",
                    "thread-1",
                    user_id="user-1",
                    status="success",
                    thread_status="idle",
                    webhook_job=None,
                    owner=owner,
                )

        # Each finalize locks the thread, then writes the run.
        dev, worker = (
            call.args[0].compile(dialect=postgresql.dialect()) for call in session.execute.await_args_list[1::2]
        )
        assert "claimed_by" not in str(dev)
        assert "(runs.claimed_by IS NULL OR runs.claimed_by = %(claimed_by_1)s)" in str(worker)
        assert worker.params["claimed_by_1"] == "worker-a"

    @pytest.mark.asyncio
    async def test_serializes_output_and_records_error_when_provided(self) -> None:
        session = _make_mock_session()
        result = MagicMock()
        result.scalar_one_or_none.return_value = "run-1"
        session.execute = AsyncMock(return_value=result)

        with (
            patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)),
            patch("aegra_api.services.run_status._safe_serialize", return_value={"key": "val"}) as mock_ser,
            patch(
                "aegra_api.services.run_status.set_thread_status_if_no_active_runs",
                new_callable=AsyncMock,
            ),
        ):
            finalized = await finalize_run(
                "run-1",
                "thread-1",
                user_id="user-1",
                status="error",
                thread_status="error",
                output={"key": "val"},
                error="something broke",
                webhook_job=None,
            )

        assert finalized is True
        mock_ser.assert_called_once_with({"key": "val"}, "run-1")
        params = session.execute.await_args.args[0].compile().params
        assert params["error_message"] == "something broke"

    @pytest.mark.asyncio
    async def test_omits_output_serialization_when_not_provided(self) -> None:
        session = _make_mock_session()
        result = MagicMock()
        result.scalar_one_or_none.return_value = "run-1"
        session.execute = AsyncMock(return_value=result)

        with (
            patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)),
            patch("aegra_api.services.run_status._safe_serialize") as mock_ser,
            patch(
                "aegra_api.services.run_status.set_thread_status_if_no_active_runs",
                new_callable=AsyncMock,
            ),
        ):
            await finalize_run(
                "run-1",
                "thread-1",
                user_id="user-1",
                status="success",
                thread_status="idle",
                webhook_job=None,
            )

        mock_ser.assert_not_called()

    @pytest.mark.asyncio
    async def test_skips_run_that_is_already_terminal(self) -> None:
        session = _make_mock_session()
        result = MagicMock()
        result.scalar_one_or_none.return_value = None
        session.execute = AsyncMock(return_value=result)

        with (
            patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)),
            patch(
                "aegra_api.services.run_status.set_thread_status_if_no_active_runs",
                new_callable=AsyncMock,
            ) as mock_set_thread,
        ):
            finalized = await finalize_run(
                "run-1",
                "thread-1",
                user_id="user-1",
                status="success",
                thread_status="idle",
                webhook_job=None,
            )

        assert finalized is False
        mock_set_thread.assert_not_awaited()
        session.commit.assert_not_awaited()
        session.rollback.assert_awaited_once()


def _session_whose_update(*, wins: bool, events: list[str]) -> AsyncMock:
    """A session whose conditional UPDATE matches the run when *wins*, recording each commit in *events*."""
    session = _make_mock_session()
    result = MagicMock()
    result.scalar_one_or_none.return_value = "run-1" if wins else None
    session.execute = AsyncMock(return_value=result)
    session.commit = AsyncMock(side_effect=lambda: events.append("commit"))
    return session


class TestFinalizeRunReport:
    """finalize_run reports the run exactly when its update wins, so no caller can send a second webhook."""

    @staticmethod
    async def _finalize(*, wins: bool, **kwargs: Any) -> tuple[bool, MagicMock, list[str]]:
        events: list[str] = []
        session = _session_whose_update(wins=wins, events=events)
        with (
            patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)),
            patch("aegra_api.services.run_status.set_thread_status_if_no_active_runs", new_callable=AsyncMock),
            patch(
                "aegra_api.services.run_status.report_run", side_effect=lambda *_a, **_k: events.append("report")
            ) as mock_report,
        ):
            finalized = await finalize_run("run-1", "thread-1", user_id="user-1", **kwargs)
        return finalized, mock_report, events

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("kwargs", "expected_error"),
        [
            ({"status": "success", "thread_status": "idle"}, None),
            ({"status": "error", "thread_status": "error", "error": "boom"}, {"error": "Error", "message": "boom"}),
            (
                {"status": "error", "thread_status": "error", "error": "graph exploded", "error_type": "RuntimeError"},
                {"error": "RuntimeError", "message": "graph exploded"},
            ),
        ],
        ids=["success", "error without a type", "error with its type"],
    )
    async def test_winning_update_reports_the_status_and_error_it_committed(
        self, kwargs: dict[str, Any], expected_error: dict[str, str] | None
    ) -> None:
        job = MagicMock()

        finalized, mock_report, events = await self._finalize(wins=True, webhook_job=job, **kwargs)

        assert finalized is True
        assert events == ["commit", "report"]
        reported_job, outcome = mock_report.call_args.args
        assert reported_job is job
        assert mock_report.call_args.kwargs == {"run_id": "run-1"}
        assert outcome.status == kwargs["status"]
        assert outcome.error == expected_error
        assert outcome.values is None

    @pytest.mark.asyncio
    async def test_losing_update_leaves_the_report_to_the_actor_that_won(self) -> None:
        finalized, mock_report, events = await self._finalize(
            wins=False, status="success", thread_status="idle", webhook_job=MagicMock()
        )

        assert finalized is False
        mock_report.assert_not_called()
        assert events == []


class TestSetThreadValues:
    @pytest.mark.asyncio
    async def test_writes_values_scoped_to_owner_and_only_over_older_checkpoints(self) -> None:
        session = _make_mock_session()
        thread_values = ThreadValues(values={"count": 1}, interrupts={"task-1": []}, checkpoint_id="cp-2")

        await set_thread_values(session, "thread-1", thread_values, user_id="user-1")

        compiled = session.execute.await_args.args[0].compile(dialect=postgresql.dialect())
        sql = str(compiled)
        assert "thread.user_id = " in sql
        assert "thread.values_checkpoint_id IS NULL OR thread.values_checkpoint_id <= " in sql
        assert compiled.params["user_id_1"] == "user-1"
        assert compiled.params["values_checkpoint_id_1"] == "cp-2"
        assert compiled.params["values_json"] == {"count": 1}
        assert compiled.params["interrupts_json"] == {"task-1": []}
        session.commit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_state_without_a_checkpoint_only_fills_an_empty_cache(self) -> None:
        session = _make_mock_session()

        await set_thread_values(
            session, "thread-1", ThreadValues(values={}, interrupts={}, checkpoint_id=None), user_id="user-1"
        )

        sql = str(session.execute.await_args.args[0].compile(dialect=postgresql.dialect()))
        assert "thread.values_checkpoint_id IS NULL" in sql
        assert "<=" not in sql

    @pytest.mark.asyncio
    async def test_store_commits_the_write(self) -> None:
        session = _make_mock_session()
        thread_values = ThreadValues(values={}, interrupts={}, checkpoint_id="cp-1")

        with patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)):
            await store_thread_values("thread-1", thread_values, user_id="user-1")

        session.execute.assert_awaited_once()
        session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_store_rolls_back_and_keeps_going_when_the_write_fails(self) -> None:
        session = _make_mock_session()
        session.execute = AsyncMock(side_effect=DBAPIError("UPDATE", {}, Exception("invalid json")))
        thread_values = ThreadValues(values={}, interrupts={}, checkpoint_id="cp-1")

        with patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)):
            await store_thread_values("thread-1", thread_values, user_id="user-1")

        session.commit.assert_not_awaited()
        session.rollback.assert_awaited_once()


@asynccontextmanager
async def _savepoint() -> AsyncIterator[None]:
    # Real context manager: an AsyncMock one would swallow the cache write error.
    yield


class TestFinalizeRunThreadValues:
    @staticmethod
    def _session(*, cache_write_fails: bool) -> AsyncMock:
        session = _make_mock_session()
        won = MagicMock()
        won.scalar_one_or_none.return_value = "run-1"
        cache_error = DBAPIError("UPDATE", {}, Exception("invalid json"))
        # finalize_run locks the thread row first, then CASes the run, then writes the cache.
        session.execute = AsyncMock(side_effect=[MagicMock(), won, cache_error if cache_write_fails else MagicMock()])
        session.begin_nested = MagicMock(side_effect=lambda: _savepoint())
        return session

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cache_write_fails", [False, True])
    async def test_caches_values_in_a_savepoint_and_still_commits_the_terminal_status(
        self, cache_write_fails: bool
    ) -> None:
        session = self._session(cache_write_fails=cache_write_fails)
        thread_values = ThreadValues(values={"count": 1}, interrupts={}, checkpoint_id="cp-1")

        with (
            patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)),
            patch("aegra_api.services.run_status.set_thread_status_if_no_active_runs", new_callable=AsyncMock),
        ):
            finalized = await finalize_run(
                "run-1",
                "thread-1",
                user_id="user-1",
                status="error",
                thread_status="error",
                webhook_job=None,
                thread_values=thread_values,
            )

        assert finalized is True
        session.begin_nested.assert_called_once()
        cache_update = session.execute.await_args_list[2].args[0].compile().params
        assert cache_update["values_checkpoint_id"] == "cp-1"
        session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_without_thread_values_the_cache_is_left_alone(self) -> None:
        session = self._session(cache_write_fails=False)

        with (
            patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)),
            patch("aegra_api.services.run_status.set_thread_status_if_no_active_runs", new_callable=AsyncMock),
        ):
            await finalize_run(
                "run-1", "thread-1", user_id="user-1", status="error", thread_status="error", webhook_job=None
            )

        session.begin_nested.assert_not_called()
        assert session.execute.await_count == 2  # thread lock + run CAS


class TestSetThreadStatus:
    @pytest.mark.asyncio
    async def test_updates_thread_status(self) -> None:
        session = _make_mock_session()
        mock_result = MagicMock()
        mock_result.rowcount = 1
        session.execute = AsyncMock(return_value=mock_result)

        await set_thread_status(session, "thread-1", "idle")

        session.execute.assert_awaited_once()
        session.commit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_raises_when_thread_not_found(self) -> None:
        session = _make_mock_session()
        mock_result = MagicMock()
        mock_result.rowcount = 0
        session.execute = AsyncMock(return_value=mock_result)

        with pytest.raises(ValueError, match="Thread 'thread-missing' not found"):
            await set_thread_status(session, "thread-missing", "idle")


class TestSetThreadStatusIfNoActiveRuns:
    @pytest.mark.asyncio
    async def test_updates_owned_threads_without_committing(self) -> None:
        session = _make_mock_session()

        await set_thread_status_if_no_active_runs(
            session,
            ["thread-1"],
            "idle",
            user_id="user-1",
        )

        session.execute.assert_awaited_once()
        statement = session.execute.await_args.args[0]
        compiled = statement.compile()
        sql = str(compiled)
        assert "thread.user_id" in sql
        assert "runs.user_id" in sql
        assert list(compiled.params.values()).count("user-1") == 2
        session.commit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_skips_database_when_thread_ids_are_empty(self) -> None:
        session = _make_mock_session()

        await set_thread_status_if_no_active_runs(session, [], "idle", user_id="user-1")

        session.execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_only_if_status_leaves_a_thread_that_moved_on(self) -> None:
        # Recovery settles threads in a second transaction; a newer run may have paused the thread
        # in between, and its ``interrupted`` must survive the old run's ``idle``.
        session = _make_mock_session()

        await set_thread_status_if_no_active_runs(
            session, ["thread-1"], "idle", user_id="user-1", only_if_status="busy"
        )

        sql = str(session.execute.await_args.args[0].compile(compile_kwargs={"literal_binds": True}))
        assert "thread.status = 'busy'" in sql


class TestInterruptUnownedRun:
    @pytest.mark.asyncio
    async def test_reconciles_run_and_thread_in_one_transaction(self, _no_queue_dispatch: AsyncMock) -> None:
        session = _make_mock_session()
        result = MagicMock()
        result.scalar_one_or_none.return_value = "run-1"
        session.execute = AsyncMock(return_value=result)

        with patch(
            "aegra_api.services.run_status.set_thread_status_if_no_active_runs",
            new_callable=AsyncMock,
        ) as mock_set_thread:
            interrupted = await interrupt_unowned_run(session, "run-1", "thread-1", user_id="user-1", webhook_job=None)

        assert interrupted is True
        statement = session.execute.await_args.args[0]
        compiled = statement.compile()
        sql = str(compiled)
        assert "runs.user_id" in sql
        assert "runs.claimed_by IS NULL" in sql
        assert "runs.lease_expires_at <" in sql
        assert "user-1" in compiled.params.values()
        mock_set_thread.assert_awaited_once_with(session, ["thread-1"], "idle", user_id="user-1")
        session.commit.assert_awaited_once()
        # Whether the queue may move is the caller's call (a local task may still be running).
        _no_queue_dispatch.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_does_not_commit_when_live_owner_wins_race(self) -> None:
        session = _make_mock_session()
        result = MagicMock()
        result.scalar_one_or_none.return_value = None
        session.execute = AsyncMock(return_value=result)

        with patch(
            "aegra_api.services.run_status.set_thread_status_if_no_active_runs",
            new_callable=AsyncMock,
        ) as mock_set_thread:
            interrupted = await interrupt_unowned_run(session, "run-1", "thread-1", user_id="user-1", webhook_job=None)

        assert interrupted is False
        mock_set_thread.assert_not_awaited()
        session.commit.assert_not_awaited()
        # Thread row locked first (gate lock order) inside a savepoint; a live owner means nothing
        # was written, so the savepoint rolls back to free the lock without expiring the session.
        session.begin_nested.return_value.rollback.assert_awaited_once()
        session.rollback.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_winning_interrupt_reports_the_run_right_after_its_commit(self) -> None:
        events: list[str] = []
        session = _session_whose_update(wins=True, events=events)
        job = MagicMock()

        with (
            patch("aegra_api.services.run_status.set_thread_status_if_no_active_runs", new_callable=AsyncMock),
            patch(
                "aegra_api.services.run_status.report_run", side_effect=lambda *_a, **_k: events.append("report")
            ) as mock_report,
        ):
            await interrupt_unowned_run(session, "run-1", "thread-1", user_id="user-1", webhook_job=job)

        assert events == ["commit", "report"]
        reported_job, outcome = mock_report.call_args.args
        assert reported_job is job
        assert mock_report.call_args.kwargs == {"run_id": "run-1"}
        assert outcome.status == "interrupted"
        assert outcome.error is None

    @pytest.mark.asyncio
    async def test_interrupt_that_loses_to_a_live_owner_reports_nothing(self) -> None:
        session = _session_whose_update(wins=False, events=[])

        with (
            patch("aegra_api.services.run_status.set_thread_status_if_no_active_runs", new_callable=AsyncMock),
            patch("aegra_api.services.run_status.report_run") as mock_report,
        ):
            await interrupt_unowned_run(session, "run-1", "thread-1", user_id="user-1", webhook_job=MagicMock())

        mock_report.assert_not_called()


class TestSafeSerialize:
    def test_returns_serialized_output(self) -> None:
        with patch("aegra_api.services.run_status._serializer") as mock_ser:
            mock_ser.serialize.return_value = {"a": 1}
            result = _safe_serialize({"a": 1}, "run-1")

        assert result == {"a": 1}

    def test_returns_fallback_on_failure(self) -> None:
        with patch("aegra_api.services.run_status._serializer") as mock_ser:
            mock_ser.serialize.side_effect = TypeError("boom")
            result = _safe_serialize(object(), "run-1")

        assert result["error"] == "Output serialization failed"
        assert "original_type" in result


class TestStrandedQueuesStmt:
    """The recovery sweeps' scan: queued runs on a thread nothing occupies, honouring the paused-thread policy."""

    @staticmethod
    def _sql() -> str:
        return str(stranded_queues_stmt().compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))

    def test_skips_occupied_threads(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings.multitask, "MULTITASK_PAUSED_THREAD_POLICY", "admit")
        sql = self._sql()
        assert "runs.status = 'queued'" in sql
        assert "NOT (EXISTS" in sql and "runs_1.status IN ('pending', 'running')" in sql

    def test_reject_policy_skips_paused_threads_unless_the_run_may_start_on_a_pause(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The SQL twin of may_start_on_thread: the same flag the dispatch reads.
        monkeypatch.setattr(settings.multitask, "MULTITASK_PAUSED_THREAD_POLICY", "reject")
        sql = self._sql()
        assert "JOIN thread" in sql
        assert "thread.status != 'interrupted'" in sql
        assert f"CAST((runs.execution_params ->> '{RUNS_ON_PAUSE_KEY}') AS BOOLEAN) IS true" in sql

    def test_admit_policy_does_not_join_threads(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings.multitask, "MULTITASK_PAUSED_THREAD_POLICY", "admit")
        assert "JOIN" not in self._sql()


class TestMayStartOnThread:
    """Whether dispatch may promote a parked run onto its thread (Python twin of the sweep's filter)."""

    @pytest.mark.parametrize(
        ("policy", "thread_status", "params", "expected"),
        [
            ("reject", "interrupted", {}, False),  # fresh input would consume the pending interrupt
            ("reject", "interrupted", None, False),
            ("reject", "interrupted", {RUNS_ON_PAUSE_KEY: True}, True),  # update/goto or a replacement
            ("reject", "idle", {}, True),
            ("admit", "interrupted", {}, True),
        ],
    )
    def test_policy(
        self,
        monkeypatch: pytest.MonkeyPatch,
        policy: str,
        thread_status: str,
        params: dict[str, Any] | None,
        expected: bool,
    ) -> None:
        monkeypatch.setattr(settings.multitask, "MULTITASK_PAUSED_THREAD_POLICY", policy)
        assert may_start_on_thread(thread_status, params) is expected


class TestStampInterruptRequested:
    @pytest.mark.asyncio
    async def test_stamps_only_an_active_unstamped_run_and_commits(self) -> None:
        session = _make_mock_session()

        await stamp_interrupt_requested(session, "run-1", user_id="user-1")

        sql = str(
            session.execute.await_args.args[0].compile(
                dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
            )
        )
        assert "runs.status IN ('pending', 'running')" in sql
        assert f"(runs.execution_params ->> '{INTERRUPT_REQUESTED_KEY}') IS NULL" in sql  # the first stamp stays
        assert "||" in sql and "jsonb_build_object" in sql  # merged in the database, other keys kept
        session.commit.assert_awaited_once()


def _ended_row(run_id: str, thread_id: str = "thread-1", user_id: str = "user-1") -> tuple[Any, ...]:
    """A RETURNING row of a bulk terminal UPDATE: run, thread, owner, execution_params, assistant, created."""
    return (run_id, thread_id, user_id, None, "asst-1", None)


class TestDropQueuedRuns:
    @pytest.mark.asyncio
    async def test_ends_parked_rows_reports_them_and_closes_their_streams(self) -> None:
        session = AsyncMock()
        result = MagicMock()
        result.all.return_value = [_ended_row("q1"), _ended_row("q2")]
        session.execute = AsyncMock(return_value=result)
        events: list[str] = []
        session.commit = AsyncMock(side_effect=lambda: events.append("commit"))

        with (
            patch("aegra_api.services.run_status.job_for_webhook", return_value=MagicMock(name="job")),
            patch(
                "aegra_api.services.run_status.report_run",
                side_effect=lambda job, outcome, *, run_id: events.append(f"{run_id}:{outcome.status}"),
            ),
            patch(
                "aegra_api.services.run_status.streaming_service.signal_run_cancelled",
                new_callable=AsyncMock,
                side_effect=lambda run_id: events.append(f"{run_id}:stream closed"),
            ),
        ):
            dropped = await drop_queued_runs(session, "thread-1", user_id="user-1")

        assert dropped == ["q1", "q2"]
        # Reported after the commit that ended them; the thread is not touched (a single execute).
        assert events == ["commit", "q1:interrupted", "q2:interrupted", "q1:stream closed", "q2:stream closed"]
        assert session.execute.await_count == 1
        sql = str(
            session.execute.await_args.args[0].compile(
                dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
            )
        )
        assert "runs.status = 'queued'" in sql and "'interrupted'" in sql and "runs.user_id = 'user-1'" in sql

    @pytest.mark.asyncio
    async def test_one_run_by_id(self) -> None:
        session = AsyncMock()
        result = MagicMock()
        result.all.return_value = []
        session.execute = AsyncMock(return_value=result)

        assert await drop_queued_runs(session, "thread-1", user_id="user-1", run_id="q1") == []
        sql = str(
            session.execute.await_args.args[0].compile(
                dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
            )
        )
        assert "runs.run_id = 'q1'" in sql
        session.commit.assert_not_awaited()  # promoted meanwhile: nothing ended, the caller cancels it as active

    @pytest.mark.asyncio
    async def test_a_stream_that_cannot_be_closed_does_not_fail_the_drop(self) -> None:
        session = AsyncMock()
        result = MagicMock()
        result.all.return_value = [_ended_row("q1")]
        session.execute = AsyncMock(return_value=result)

        with patch(
            "aegra_api.services.run_status.streaming_service.signal_run_cancelled",
            new_callable=AsyncMock,
            side_effect=RedisError("down"),
        ):
            assert await drop_queued_runs(session, "thread-1", user_id="user-1") == ["q1"]


class TestPreemptionStamp:
    def test_mark_and_read(self) -> None:
        run = MagicMock()
        run.execution_params = {"behavior": {"multitask_strategy": "enqueue"}}
        now = datetime(2026, 10, 19, tzinfo=UTC)

        mark_interrupt_requested(run, now=now)

        assert run.execution_params["behavior"] == {"multitask_strategy": "enqueue"}  # rest preserved
        assert run.execution_params[INTERRUPT_REQUESTED_KEY] == now.isoformat()
        assert interrupt_requested(run.execution_params) is True
        assert interrupt_requested({}) is False and interrupt_requested(None) is False

    def test_first_stamp_is_kept(self) -> None:
        # A repeated interrupt double-text must not restart the pre-emption timeout clock.
        run = MagicMock()
        run.execution_params = {}
        first = datetime(2026, 10, 19, tzinfo=UTC)

        mark_interrupt_requested(run, now=first)
        mark_interrupt_requested(run, now=datetime(2026, 10, 19, 0, 0, 30, tzinfo=UTC))

        assert run.execution_params[INTERRUPT_REQUESTED_KEY] == first.isoformat()

    def test_sql_expression_reads_the_key_as_text(self) -> None:
        sql = str(
            interrupt_requested_expr()
            .is_(None)
            .compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})
        )
        assert "runs.execution_params ->> '_interrupt_requested_at'" in sql

    @pytest.mark.asyncio
    async def test_overdue_preemptions_are_interrupted_and_threads_freed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings.multitask, "MULTITASK_PREEMPT_TIMEOUT_SECONDS", 60)
        session = AsyncMock()
        result = MagicMock()
        result.all.return_value = [_ended_row("run-1"), _ended_row("run-2")]
        session.execute = AsyncMock(return_value=result)

        with (
            patch(
                "aegra_api.services.run_status.set_thread_status_if_no_active_runs", new_callable=AsyncMock
            ) as mock_thread,
            patch("aegra_api.services.run_status.job_for_webhook", return_value=MagicMock(name="job")),
            patch("aegra_api.services.run_status.report_run") as mock_report,
            patch("aegra_api.services.run_status.stop_waiting_for_executor") as mock_release,
            patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)),
        ):
            done = await finalize_overdue_preemptions()

        assert done == ["run-1", "run-2"]
        # Their tasks may never exit, so the reports go out now instead of waiting for them.
        assert [c.args[0] for c in mock_release.call_args_list] == ["run-1", "run-2"]
        sql = str(
            session.execute.await_args_list[0]
            .args[0]
            .compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})
        )
        assert "runs.status = 'running'" in sql
        assert "CAST(" in sql and "TIMESTAMP WITH TIME ZONE" in sql and "<" in sql  # stamp older than the timeout
        assert "'interrupted'" in sql
        lock_sql = str(session.execute.await_args_list[1].args[0].compile(dialect=postgresql.dialect()))
        assert "FOR UPDATE" in lock_sql and "ORDER BY thread.thread_id" in lock_sql  # thread rows locked first
        mock_thread.assert_awaited_once_with(session, {"thread-1"}, "idle", user_id="user-1", only_if_status="busy")
        assert session.commit.await_count == 2  # run rows first, thread rows in a second transaction
        # The sweep's commit ended both runs, so it reports them (a run still executing here is
        # handed to its executor by report_run itself).
        assert [(c.kwargs["run_id"], c.args[1].status) for c in mock_report.call_args_list] == [
            ("run-1", "interrupted"),
            ("run-2", "interrupted"),
        ]

    @pytest.mark.asyncio
    async def test_nothing_overdue_commits_nothing(self) -> None:
        session = AsyncMock()
        result = MagicMock()
        result.all.return_value = []
        session.execute = AsyncMock(return_value=result)

        with patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)):
            assert await finalize_overdue_preemptions() == []
        session.commit.assert_not_awaited()


class TestInterruptRunBeforeDelete:
    @staticmethod
    def _run(webhook: str | None) -> RunORM:
        job = RunJob(
            identity=RunIdentity(run_id="run-1", thread_id="thread-1", graph_id="graph-1"),
            user=User(identity="user-1"),
            behavior=RunBehavior(webhook=webhook),
        )
        return RunORM(
            run_id="run-1",
            thread_id="thread-1",
            assistant_id="asst-1",
            user_id="user-1",
            status="running",
            execution_params=job.to_execution_params(),
            created_at=datetime(2026, 11, 1, tzinfo=UTC),
        )

    @pytest.mark.asyncio
    async def test_commits_the_cancel_with_the_job_its_webhook_needs(self) -> None:
        run = self._run("https://h.example/x")

        with patch("aegra_api.services.run_status.finalize_run", new_callable=AsyncMock, return_value=True) as finalize:
            await interrupt_run_before_delete(run)

        finalize.assert_awaited_once()
        assert finalize.await_args.args == ("run-1", "thread-1")
        kwargs = finalize.await_args.kwargs
        assert {key: kwargs[key] for key in ("user_id", "status", "thread_status", "output")} == {
            "user_id": "user-1",
            "status": "interrupted",
            "thread_status": "idle",
            "output": {},
        }
        job = kwargs["webhook_job"]
        assert job.identity.run_id == "run-1"
        assert job.identity.assistant_id == "asst-1"
        assert job.identity.created_at == run.created_at
        assert job.behavior.webhook == "https://h.example/x"

    @pytest.mark.asyncio
    async def test_run_without_a_webhook_commits_the_cancel_with_no_job(self) -> None:
        with patch("aegra_api.services.run_status.finalize_run", new_callable=AsyncMock, return_value=True) as finalize:
            await interrupt_run_before_delete(self._run(None))

        assert finalize.await_args.kwargs["webhook_job"] is None
