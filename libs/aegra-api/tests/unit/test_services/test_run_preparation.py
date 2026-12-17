"""Unit tests for run_preparation helpers."""

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict
from sqlalchemy.dialects import postgresql

from aegra_api.config import CheckpointerConfig
from aegra_api.models.auth import User
from aegra_api.models.errors import DetailedHTTPException
from aegra_api.models.runs import RunCreate
from aegra_api.services import run_preparation as mod
from aegra_api.services.graph_factory import _FACTORY_CONTEXT_TYPES
from aegra_api.services.run_preparation import (
    _resolve_checkpoint,
    _resolve_durability,
    _validate_resume_command,
    get_default_durability,
    update_thread_metadata,
)

_USER = User(identity="test-user")


@pytest.fixture(autouse=True)
def _fast_settle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Collapse the resume-settle backoff so reject paths don't wait."""
    monkeypatch.setattr(mod, "_RESUME_SETTLE_INTERVAL_SECONDS", 0)


def _thread(status: str) -> SimpleNamespace:
    return SimpleNamespace(status=status)


def _session_returning(thread: object) -> AsyncMock:
    session = AsyncMock()
    session.scalar = AsyncMock(return_value=thread)
    return session


def _patch_fresh_sessions(monkeypatch: pytest.MonkeyPatch, *threads: object) -> None:
    """Make run_preparation's fresh-session poll yield the given threads in order."""
    seq = list(threads)

    async def scalar(_stmt: object) -> object:
        return seq.pop(0) if len(seq) > 1 else (seq[0] if seq else None)

    fresh = AsyncMock()
    fresh.scalar = AsyncMock(side_effect=scalar)
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=fresh)
    ctx.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(mod, "_get_session_maker", lambda: MagicMock(return_value=ctx))


class TestValidateResumeCommand:
    async def test_resume_on_interrupted_thread_passes(self) -> None:
        session = _session_returning(_thread("interrupted"))
        await _validate_resume_command(session, "t1", {"resume": "yes"}, _USER)

    async def test_resume_none_on_non_interrupted_thread_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """{"resume": None} is resume-shaped and must still be guarded — LangGraph's
        map_command drops a None resume, so it could never execute safely anyway."""
        _patch_fresh_sessions(monkeypatch, _thread("idle"))
        session = _session_returning(_thread("idle"))
        with pytest.raises(HTTPException) as exc:
            await _validate_resume_command(session, "t1", {"resume": None}, _USER)
        assert exc.value.status_code == 400

    async def test_resume_settles_when_status_flips_to_interrupted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The interrupt reaches the client before finalize commits 'interrupted';
        the guard polls a fresh session and accepts once the status settles."""
        _patch_fresh_sessions(monkeypatch, _thread("busy"), _thread("interrupted"))
        session = _session_returning(_thread("busy"))  # first (request-session) read is stale
        await _validate_resume_command(session, "t1", {"resume": "yes"}, _USER)

    async def test_resume_on_missing_thread_is_404(self) -> None:
        session = _session_returning(None)
        with pytest.raises(HTTPException) as exc:
            await _validate_resume_command(session, "t1", {"resume": None}, _USER)
        assert exc.value.status_code == 404

    async def test_non_resume_command_skips_check(self) -> None:
        session = _session_returning(_thread("idle"))
        await _validate_resume_command(session, "t1", {"goto": "node"}, _USER)
        session.scalar.assert_not_awaited()

    async def test_none_command_on_idle_thread_passes(self) -> None:
        # Fresh input now checks the thread's interrupt state (multitask HITL gate),
        # so the thread IS queried — it just passes on a non-interrupted thread.
        session = _session_returning(_thread("idle"))
        await _validate_resume_command(session, "t1", None, _USER)


class _Ctx(BaseModel):
    """Context type a graph factory declares via ``ServerRuntime[_Ctx]``."""

    prompt_version: int


class _StrictCtx(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_version: int


@pytest.fixture
def _declared_contexts() -> Iterator[dict[str, type | None]]:
    """Register factory context types for the duration of a test."""
    _FACTORY_CONTEXT_TYPES.clear()
    try:
        yield _FACTORY_CONTEXT_TYPES
    finally:
        _FACTORY_CONTEXT_TYPES.clear()


class TestValidateContextAgainstGraph:
    def test_graph_without_declared_type_accepts_anything(self, _declared_contexts: dict) -> None:
        mod._validate_context_against_graph({"anything": "goes"}, "untyped-graph")

    def test_plain_server_runtime_accepts_anything(self, _declared_contexts: dict) -> None:
        _declared_contexts["g"] = None
        mod._validate_context_against_graph({"anything": "goes"}, "g")

    def test_valid_context_passes(self, _declared_contexts: dict) -> None:
        _declared_contexts["g"] = _Ctx
        mod._validate_context_against_graph({"prompt_version": 3}, "g")

    def test_invalid_value_is_422_naming_the_field(self, _declared_contexts: dict) -> None:
        _declared_contexts["g"] = _Ctx

        with pytest.raises(HTTPException) as exc:
            mod._validate_context_against_graph({"prompt_version": "abc"}, "g")

        assert exc.value.status_code == 422
        assert "context.prompt_version" in exc.value.detail
        assert "g" in exc.value.detail

    def test_structured_errors_ride_along_in_details(self, _declared_contexts: dict) -> None:
        """Narrowed to the subclass: only it declares ``details``."""
        _declared_contexts["g"] = _Ctx

        with pytest.raises(DetailedHTTPException) as exc:
            mod._validate_context_against_graph({"prompt_version": "abc"}, "g")

        assert exc.value.details == {
            "errors": [
                {
                    "loc": ["context", "prompt_version"],
                    "msg": "Input should be a valid integer, unable to parse string as an integer",
                    "type": "int_parsing",
                }
            ]
        }

    def test_extra_forbid_rejects_instead_of_dropping_the_context(self, _declared_contexts: dict) -> None:
        """The point of ``extra="forbid"``: an unexpected key is an error, not a downgrade."""
        _declared_contexts["g"] = _StrictCtx

        with pytest.raises(HTTPException) as exc:
            mod._validate_context_against_graph({"prompt_version": 3, "typo": 1}, "g")

        assert exc.value.status_code == 422
        assert "context.typo" in exc.value.detail


class TestEveryRunCreationPathIsValidated:
    """Run rows are built in exactly one place, so one check covers every path.

    ``/threads/{id}/runs``, ``/threads/{id}/runs/stream``, ``/threads/{id}/runs/wait``,
    the stateless ``/runs*`` endpoints, the v2 ``run.start`` command, cron creation
    and the cron scheduler all reach the database through ``_prepare_run``. A new
    endpoint that builds its own ``RunORM`` would skip context validation, so fail
    here instead.
    """

    def test_run_rows_are_only_constructed_in_run_preparation(self) -> None:
        src = Path(mod.__file__).parent.parent
        constructing = sorted(
            path.relative_to(src).as_posix() for path in src.rglob("*.py") if "RunORM(" in path.read_text()
        )
        assert constructing == ["services/run_preparation.py"]


_CHECKPOINT_ID = "1ef4f797-8335-6428-8001-8a1503f9b875"
_OTHER_CHECKPOINT_ID = "1ef4f797-8335-6428-8001-8a1503f9b876"


class TestResolveCheckpoint:
    def test_returns_checkpoint_unchanged_without_checkpoint_id(self) -> None:
        request = RunCreate(assistant_id="agent", checkpoint={"checkpoint_id": "chk-1", "checkpoint_ns": ""})
        assert _resolve_checkpoint(request) == {"checkpoint_id": "chk-1", "checkpoint_ns": ""}

    def test_returns_none_when_neither_is_set(self) -> None:
        assert _resolve_checkpoint(RunCreate(assistant_id="agent", input={"x": 1})) is None

    def test_builds_checkpoint_from_top_level_checkpoint_id(self) -> None:
        request = RunCreate(assistant_id="agent", checkpoint_id=_CHECKPOINT_ID)
        assert _resolve_checkpoint(request) == {"checkpoint_id": _CHECKPOINT_ID}

    def test_keeps_other_checkpoint_keys(self) -> None:
        request = RunCreate(assistant_id="agent", checkpoint_id=_CHECKPOINT_ID, checkpoint={"checkpoint_ns": "sub"})
        assert _resolve_checkpoint(request) == {"checkpoint_id": _CHECKPOINT_ID, "checkpoint_ns": "sub"}

    def test_checkpoint_dict_wins_over_top_level_checkpoint_id(self) -> None:
        request = RunCreate(
            assistant_id="agent",
            checkpoint_id=_CHECKPOINT_ID,
            checkpoint={"checkpoint_id": _OTHER_CHECKPOINT_ID},
        )
        assert _resolve_checkpoint(request) == {"checkpoint_id": _OTHER_CHECKPOINT_ID}


def _durability_sources(
    monkeypatch: pytest.MonkeyPatch, *, env: str | None, checkpointer: CheckpointerConfig | None
) -> None:
    monkeypatch.setattr(mod.settings.checkpointer, "AEGRA_CHECKPOINT_DURABILITY", env)
    monkeypatch.setattr(mod, "load_checkpointer_config", lambda: checkpointer)


@pytest.fixture
def _fresh_default_durability() -> Iterator[None]:
    get_default_durability.cache_clear()
    yield
    get_default_durability.cache_clear()


@pytest.mark.usefixtures("_fresh_default_durability")
class TestGetDefaultDurability:
    def test_none_when_nothing_is_configured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _durability_sources(monkeypatch, env=None, checkpointer=None)
        assert get_default_durability() is None

    def test_none_when_checkpointer_block_has_no_durability(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _durability_sources(monkeypatch, env=None, checkpointer={"ttl": None})
        assert get_default_durability() is None

    def test_reads_aegra_json_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _durability_sources(monkeypatch, env=None, checkpointer={"durability": "exit"})
        assert get_default_durability() == "exit"

    def test_env_var_wins_over_aegra_json(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _durability_sources(monkeypatch, env="sync", checkpointer={"durability": "exit"})
        assert get_default_durability() == "sync"

    def test_blank_env_var_falls_through_to_aegra_json(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _durability_sources(monkeypatch, env="  ", checkpointer={"durability": "async"})
        assert get_default_durability() == "async"

    def test_env_var_is_stripped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _durability_sources(monkeypatch, env=" exit\n", checkpointer=None)
        assert get_default_durability() == "exit"

    @pytest.mark.parametrize("value", ["EXIT", "never", "0"])
    def test_invalid_env_var_raises_naming_the_variable(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        _durability_sources(monkeypatch, env=value, checkpointer=None)
        with pytest.raises(ValueError, match="AEGRA_CHECKPOINT_DURABILITY"):
            get_default_durability()

    @pytest.mark.parametrize("value", ["eventually", True, 1, {"mode": "exit"}])
    def test_invalid_aegra_json_value_raises_naming_the_key(self, monkeypatch: pytest.MonkeyPatch, value: Any) -> None:
        _durability_sources(monkeypatch, env=None, checkpointer=cast(CheckpointerConfig, {"durability": value}))
        with pytest.raises(ValueError, match=r"checkpointer\.durability"):
            get_default_durability()


class TestResolveDurability:
    @pytest.fixture(autouse=True)
    def _server_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mod, "get_default_durability", lambda: "sync")

    def test_run_durability_wins_over_alias_and_server_default(self) -> None:
        request = RunCreate(assistant_id="agent", input={"x": 1}, durability="async", checkpoint_during=False)
        assert _resolve_durability(request) == "async"

    @pytest.mark.parametrize(("checkpoint_during", "expected"), [(True, "async"), (False, "exit")])
    def test_checkpoint_during_maps_like_langgraph(self, checkpoint_during: bool, expected: str) -> None:
        request = RunCreate(assistant_id="agent", input={"x": 1}, checkpoint_during=checkpoint_during)
        assert _resolve_durability(request) == expected

    def test_falls_back_to_server_default(self) -> None:
        assert _resolve_durability(RunCreate(assistant_id="agent", input={"x": 1})) == "sync"

    def test_none_without_run_value_or_server_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mod, "get_default_durability", lambda: None)
        assert _resolve_durability(RunCreate(assistant_id="agent", input={"x": 1})) is None


class TestUpdateThreadMetadata:
    async def test_thread_owned_by_another_user_is_a_404_and_is_not_touched(self) -> None:
        session = _session_returning(SimpleNamespace(user_id="victim"))
        session.add = MagicMock()

        with pytest.raises(HTTPException) as exc_info:
            await update_thread_metadata(session, "t-1", "asst-1", "agent", user_id="attacker")

        assert exc_info.value.status_code == 404
        session.execute.assert_not_awaited()
        session.add.assert_not_called()

    async def test_missing_thread_is_created_for_the_caller(self) -> None:
        session = _session_returning(None)
        session.scalars = AsyncMock(return_value=MagicMock(first=MagicMock(return_value="t-1")))

        await update_thread_metadata(session, "t-1", "asst-1", "agent", user_id="owner")

        # Created with an insert the primary key arbitrates, so two first runs cannot both win.
        insert = session.scalars.await_args.args[0]
        assert "ON CONFLICT (thread_id) DO NOTHING" in str(insert.compile(dialect=postgresql.dialect()))
        created = insert.compile(dialect=postgresql.dialect()).params
        assert created["user_id"] == "owner"
        assert created["metadata_json"]["owner"] == "owner"
        session.execute.assert_not_awaited()

    @pytest.mark.parametrize(("rowcount", "is_404"), [(1, False), (0, True)])
    async def test_losing_the_create_race_merges_only_into_the_callers_thread(
        self, rowcount: int, is_404: bool
    ) -> None:
        session = _session_returning(None)
        # The insert wrote nothing: another first run created the thread meanwhile.
        session.scalars = AsyncMock(return_value=MagicMock(first=MagicMock(return_value=None)))
        session.execute = AsyncMock(return_value=SimpleNamespace(rowcount=rowcount))

        if is_404:
            # The incumbent is someone else's: the owner-scoped merge matches nothing.
            with pytest.raises(HTTPException) as exc_info:
                await update_thread_metadata(session, "t-1", "asst-1", "agent", user_id="owner")
            assert exc_info.value.status_code == 404
        else:
            await update_thread_metadata(session, "t-1", "asst-1", "agent", user_id="owner")

        where = str(session.execute.await_args.args[0].whereclause.compile(dialect=postgresql.dialect()))
        assert "thread.user_id" in where

    async def test_thread_gone_before_the_update_is_a_404(self) -> None:
        session = _session_returning(SimpleNamespace(user_id="owner"))
        session.execute = AsyncMock(return_value=SimpleNamespace(rowcount=0))

        with pytest.raises(HTTPException) as exc_info:
            await update_thread_metadata(session, "t-1", "asst-1", "agent", user_id="owner")

        assert exc_info.value.status_code == 404

    async def test_own_thread_update_is_scoped_to_the_caller(self) -> None:
        session = _session_returning(SimpleNamespace(user_id="owner"))

        await update_thread_metadata(session, "t-1", "asst-1", "agent", user_id="owner")

        stmt = session.execute.await_args.args[0]
        where = str(stmt.whereclause.compile(dialect=postgresql.dialect()))
        assert "thread.user_id" in where
