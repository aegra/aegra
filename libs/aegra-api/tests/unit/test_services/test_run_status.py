"""Unit tests for run_status service."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import DBAPIError

from aegra_api.core.active_runs import RunAttempt
from aegra_api.core.orm import Run as RunORM
from aegra_api.models.auth import User
from aegra_api.models.run_job import RunBehavior, RunIdentity, RunJob
from aegra_api.services.run_status import (
    _safe_serialize,
    finalize_run,
    interrupt_run_before_delete,
    interrupt_unowned_run,
    set_thread_status,
    set_thread_status_if_no_active_runs,
    set_thread_values,
    start_run,
    store_thread_values,
)
from aegra_api.services.thread_state_service import ThreadValues


def _make_mock_session() -> AsyncMock:
    """Create a mock async session with execute and commit."""
    session = AsyncMock()
    session.execute = AsyncMock()
    session.commit = AsyncMock()
    return session


def _make_mock_session_maker(session: AsyncMock) -> MagicMock:
    """Wrap a mock session in a context-manager-returning maker."""
    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=False)
    maker = MagicMock(return_value=ctx)
    return maker


def _won_row(claim_id: str | None = "claim-1") -> MagicMock:
    """The row a winning terminal UPDATE returns, with the claim it displaced."""
    return MagicMock(run_id="run-1", claimed_by=claim_id)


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


class TestFinalizeRun:
    async def test_heartbeat_observing_own_terminal_commit_does_not_suppress_report(self) -> None:
        session = _session_whose_update(wins=True, events=[])
        attempt = RunAttempt("run-1", "worker")
        committing = asyncio.Event()
        acknowledged = asyncio.Event()

        async def commit() -> None:
            committing.set()
            await acknowledged.wait()

        async def finish() -> None:
            assert await finalize_run(
                "run-1",
                "thread-1",
                user_id="user-1",
                status="success",
                thread_status="idle",
                webhook_job=None,
                attempt=attempt,
            )

        session.commit.side_effect = commit
        with (
            patch("aegra_api.services.run_status._get_session_maker", return_value=_make_mock_session_maker(session)),
            patch("aegra_api.services.run_status.report_run") as report,
        ):
            attempt.job_task = asyncio.create_task(finish())
            await asyncio.wait_for(committing.wait(), timeout=1)
            # PostgreSQL has released the row lock, but the commit reply is still in flight.
            attempt.lose_claim()
            acknowledged.set()
            await attempt.job_task

        report.assert_called_once()
        assert report.call_args.args[1].status == "success"

    @pytest.mark.asyncio
    async def test_finalizes_only_an_active_run(self) -> None:
        session = _make_mock_session()
        result = MagicMock()
        result.one_or_none.return_value = _won_row()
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
        locking_read, update = str(compiled).split("FOR UPDATE")
        assert "runs.user_id" in locking_read
        assert "runs.user_id" in update
        assert "user-1" in compiled.params.values()
        mock_set_thread.assert_awaited_once_with(session, ["thread-1"], "idle", user_id="user-1")
        session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_serializes_output_and_records_error_when_provided(self) -> None:
        session = _make_mock_session()
        result = MagicMock()
        result.one_or_none.return_value = _won_row()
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
        result.one_or_none.return_value = _won_row()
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
    @pytest.mark.parametrize("reassigned", [False, True])
    async def test_skips_terminal_or_reassigned_run(self, reassigned: bool) -> None:
        attempt = RunAttempt("run-1", "worker") if reassigned else None
        session = _make_mock_session()
        result = MagicMock()
        result.one_or_none.return_value = None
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
                thread_values=ThreadValues(values={"stale": True}, interrupts={}, checkpoint_id="cp-2"),
                attempt=attempt,
            )

        assert finalized is False
        session.begin_nested.assert_not_called()
        mock_set_thread.assert_not_awaited()
        session.commit.assert_not_awaited()
        session.rollback.assert_awaited_once()


def _session_whose_update(*, wins: bool, events: list[str]) -> AsyncMock:
    """A session whose conditional UPDATE matches the run when *wins*, recording each commit in *events*."""
    session = _make_mock_session()
    result = MagicMock()
    result.one_or_none.return_value = _won_row() if wins else None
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
        assert mock_report.call_args.kwargs == {"run_id": "run-1", "claim_id": "claim-1"}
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
        won.one_or_none.return_value = _won_row()
        cache_error = DBAPIError("UPDATE", {}, Exception("invalid json"))
        session.execute = AsyncMock(side_effect=[won, cache_error if cache_write_fails else MagicMock()])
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
        cache_update = session.execute.await_args_list[1].args[0].compile().params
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
        assert session.execute.await_count == 1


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


class TestInterruptUnownedRun:
    @pytest.mark.asyncio
    async def test_reconciles_run_and_thread_in_one_transaction(self) -> None:
        session = _make_mock_session()
        result = MagicMock()
        result.one_or_none.return_value = _won_row()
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

    @pytest.mark.asyncio
    async def test_does_not_commit_when_live_owner_wins_race(self) -> None:
        session = _make_mock_session()
        result = MagicMock()
        result.one_or_none.return_value = None
        session.execute = AsyncMock(return_value=result)

        with patch(
            "aegra_api.services.run_status.set_thread_status_if_no_active_runs",
            new_callable=AsyncMock,
        ) as mock_set_thread:
            interrupted = await interrupt_unowned_run(session, "run-1", "thread-1", user_id="user-1", webhook_job=None)

        assert interrupted is False
        mock_set_thread.assert_not_awaited()
        session.commit.assert_not_awaited()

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
        assert mock_report.call_args.kwargs == {"run_id": "run-1", "claim_id": "claim-1"}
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
