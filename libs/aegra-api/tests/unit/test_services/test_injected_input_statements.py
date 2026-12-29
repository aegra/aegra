"""The statements the injected-input storage sends: every one stays inside the caller's thread.

These run without a database; ``tests/integration/test_injected_input_db.py`` runs the same
operations against PostgreSQL.
"""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import ClauseElement

from aegra_api.services import injected_input
from aegra_api.services.injected_input import (
    InjectedInput,
    holds_message,
    mark_delivered,
    store_message,
    thread_admission,
)


class _Session:
    """Records each statement and answers ``scalar`` and ``scalars`` from queues; ``execute`` returns ``claimed``."""

    def __init__(self, *, scalars: list[Any] | None = None, scalar: list[Any] | None = None) -> None:
        self.statements: list[ClauseElement] = []
        self.commits = 0
        self.claimed: list[str] = []
        self._scalars = scalars or []
        self._scalar = scalar or []

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def execute(self, stmt: ClauseElement) -> MagicMock:
        self.statements.append(stmt)
        result = MagicMock()
        result.scalars.return_value.all.return_value = self.claimed
        result.all.return_value = []
        return result

    async def scalar(self, stmt: ClauseElement) -> Any:
        self.statements.append(stmt)
        return self._scalar.pop(0)

    async def scalars(self, stmt: ClauseElement) -> MagicMock:
        self.statements.append(stmt)
        result = MagicMock()
        result.all.return_value = self._scalars
        return result

    async def commit(self) -> None:
        self.commits += 1


def _sql(stmt: ClauseElement) -> tuple[str, dict[str, Any]]:
    compiled = stmt.compile(dialect=postgresql.dialect())
    params: dict[str, Any] = {**(compiled.params or {})}
    return str(compiled), params


def _where(stmt: ClauseElement) -> str:
    """The statement's WHERE clause with every value rendered in place."""
    text = str(stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))
    return text.split("WHERE", 1)[1]


def _assert_available_to_this_attempt(stmt: ClauseElement) -> None:
    """The statement keeps to undelivered messages that are unclaimed, held by an ended run, or open to r1's attempt a1.

    Outside a graph node the calling task is NULL.
    """
    where = _where(stmt)
    assert "run_inputs.delivered IS false" in where
    assert "run_inputs.taken_by_run IS NULL" in where
    assert "run_inputs.taken_by_run = 'r1'" in where
    assert "run_inputs.taken_by_attempt IS DISTINCT FROM 'a1'" in where
    assert "run_inputs.taken_by_task IS NOT DISTINCT FROM NULL" in where
    assert "runs.status IN ('pending', 'running')" in where


def _scoped_to(stmt: ClauseElement, table: str, **columns: str) -> bool:
    """Whether the statement filters ``table`` on each column and binds each value."""
    text, params = _sql(stmt)
    return all(f"{table}.{column} = " in text and value in params.values() for column, value in columns.items())


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> _Session:
    recorder = _Session()
    monkeypatch.setattr(injected_input, "_get_session_maker", lambda: lambda: recorder)
    return recorder


def _reader() -> InjectedInput:
    return InjectedInput(run_id="r1", thread_id="t1", user_id="u1", attempt="a1")


class TestReaderStatements:
    async def test_accept_marks_only_the_callers_run(self, session: _Session) -> None:
        await _reader().accept()

        (stmt,) = session.statements
        assert _sql(stmt)[0].startswith("UPDATE runs SET accepts_input_inject")
        assert _scoped_to(stmt, "runs", run_id="r1", user_id="u1")
        assert session.commits == 1

    async def test_pending_reads_the_callers_thread_in_send_order(self, session: _Session) -> None:
        assert await _reader().pending() == []

        (stmt,) = session.statements
        assert _scoped_to(stmt, "run_inputs", thread_id="t1", user_id="u1")
        assert _sql(stmt)[0].rstrip().endswith("ORDER BY run_inputs.seq")
        _assert_available_to_this_attempt(stmt)

    async def test_take_claims_within_the_callers_thread_for_this_attempt(self, session: _Session) -> None:
        session.claimed = ["m2", "m1"]

        claimed = await _reader().take(["m1", "m2", "m3"])

        assert claimed == ["m1", "m2"]
        (stmt,) = session.statements
        text, params = _sql(stmt)
        assert text.startswith("UPDATE run_inputs SET taken_by_run")
        assert _scoped_to(stmt, "run_inputs", thread_id="t1", user_id="u1")
        assert params["taken_by_run"] == "r1"
        assert params["taken_by_attempt"] == "a1"
        _assert_available_to_this_attempt(stmt)
        assert session.commits == 1

    async def test_take_of_nothing_sends_no_statement(self, session: _Session) -> None:
        assert await _reader().take([]) == []
        assert session.statements == []

    async def test_release_gives_back_only_this_attempts_tasks(self, session: _Session) -> None:
        await _reader().release({"call_model:t1"})

        (stmt,) = session.statements
        assert _scoped_to(stmt, "run_inputs", thread_id="t1", user_id="u1", taken_by_attempt="a1")
        assert ["call_model:t1"] in _sql(stmt)[1].values()

    async def test_release_of_nothing_sends_no_statement(self, session: _Session) -> None:
        await _reader().release(set())
        assert session.statements == []


class TestThreadStatements:
    @pytest.mark.parametrize(
        ("declarations", "expected"),
        [([], "no_active_run"), ([False], "not_accepting"), ([False, True], "accepting")],
    )
    async def test_admission_reads_the_callers_active_runs(self, declarations: list[bool], expected: str) -> None:
        recorder = _Session(scalars=declarations)

        admission = await thread_admission(cast(AsyncSession, recorder), thread_id="t1", user_id="u1")

        assert admission == expected
        (stmt,) = recorder.statements
        assert _scoped_to(stmt, "runs", thread_id="t1", user_id="u1")
        assert ["pending", "running"] in _sql(stmt)[1].values()

    @pytest.mark.parametrize(
        ("inserted", "same", "expected"), [(7, None, True), (None, True, True), (None, False, False)]
    )
    async def test_store_drops_the_threads_expired_messages_then_stores_once(
        self, inserted: int | None, same: bool | None, expected: bool
    ) -> None:
        recorder = _Session(scalar=[inserted, same])
        message = {"role": "user", "content": "hi", "id": "m1"}

        stored = await store_message(
            cast(AsyncSession, recorder), thread_id="t1", user_id="u1", message_id="m1", message=message
        )

        assert stored is expected
        delete, insert, *compare = recorder.statements
        assert _sql(delete)[0].startswith("DELETE FROM run_inputs")
        assert _scoped_to(delete, "run_inputs", thread_id="t1", user_id="u1")
        insert_text, insert_params = _sql(insert)
        assert "ON CONFLICT (thread_id, message_id) DO NOTHING" in insert_text
        assert (insert_params["thread_id"], insert_params["user_id"]) == ("t1", "u1")
        assert len(compare) == (0 if inserted else 1)
        for stmt in compare:
            assert _scoped_to(stmt, "run_inputs", thread_id="t1", user_id="u1")
        assert recorder.commits == 1

    @pytest.mark.parametrize("found", [True, False])
    async def test_holds_message_reads_the_callers_unexpired_copy_and_writes_nothing(self, found: bool) -> None:
        recorder = _Session(scalar=[found])
        message = {"role": "user", "content": "hi", "id": "m1"}

        held = await holds_message(
            cast(AsyncSession, recorder), thread_id="t1", user_id="u1", message_id="m1", message=message
        )

        assert held is found
        (stmt,) = recorder.statements
        text, params = _sql(stmt)
        assert text.startswith("SELECT EXISTS")
        assert _scoped_to(stmt, "run_inputs", thread_id="t1", user_id="u1", message_id="m1")
        assert "run_inputs.message = " in text
        assert message in params.values()
        assert "NOT (run_inputs.created_at <= now() - " in text
        assert recorder.commits == 0

    async def test_mark_delivered_settles_only_what_this_run_holds(self, session: _Session) -> None:
        await mark_delivered(run_id="r1", thread_id="t1", user_id="u1")

        settle, drop = session.statements
        assert _sql(settle)[0].startswith("UPDATE run_inputs SET delivered")
        assert _scoped_to(settle, "run_inputs", thread_id="t1", user_id="u1", taken_by_run="r1")
        assert _sql(drop)[0].startswith("DELETE FROM run_inputs")
        assert _scoped_to(drop, "run_inputs", thread_id="t1", user_id="u1")
        assert session.commits == 1
