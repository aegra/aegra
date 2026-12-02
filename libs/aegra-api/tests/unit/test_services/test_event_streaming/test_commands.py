"""Tests for v2 command dispatch (run.start, input.respond, errors)."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from aegra_api.models import User
from aegra_api.services import run_preparation
from aegra_api.services.event_streaming import commands as cmd

_CHECKPOINT_ID = "1ef4f797-8335-6428-8001-8a1503f9b875"


@pytest.fixture
def user() -> User:
    return User(identity="u1")


@pytest.fixture
def prepared_run(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Stub _prepare_run to return a fixed run_id without touching the DB."""
    mock = AsyncMock(return_value=("run-xyz", object(), object()))
    monkeypatch.setattr(cmd, "_prepare_run", mock)
    return mock


async def _dispatch(payload: dict[str, Any], user: User, *, session: Any = None) -> tuple[dict, str | None]:
    if session is None:
        # Default session: no thread row and no in-flight run, so the run.start
        # interrupt classification neither converts to a resume nor settle-polls.
        session = AsyncMock()
        session.scalar = AsyncMock(return_value=None)
    return await cmd.handle_command(payload, session=session, thread_id="t1", user=user)


class TestRunStart:
    async def test_run_start_returns_run_id(self, prepared_run: AsyncMock, user: User) -> None:
        resp, run_id = await _dispatch(
            {"id": 1, "method": "run.start", "params": {"assistant_id": "agent", "input": {"messages": []}}},
            user,
        )
        assert resp == {
            "type": "success",
            "id": 1,
            "result": {"run_id": "run-xyz"},
            "meta": {"applied_through_seq": 0},
        }
        assert run_id == "run-xyz"

    async def test_run_start_builds_runcreate(self, prepared_run: AsyncMock, user: User) -> None:
        await _dispatch(
            {
                "id": 1,
                "method": "run.start",
                "params": {
                    "assistant_id": "agent",
                    "input": {"x": 1},
                    "config": {"c": 2},
                    "context": {"tenant_id": "acme"},
                },
            },
            user,
        )
        request = prepared_run.call_args.args[2]
        assert request.assistant_id == "agent"
        assert request.input == {"x": 1}
        assert request.config == {"c": 2}
        assert request.context == {"tenant_id": "acme"}
        # v2 runs are flagged for the native v3 stream path.
        assert prepared_run.call_args.kwargs["event_streaming_v2"] is True

    async def test_run_start_forwards_interrupt_breakpoints(self, prepared_run: AsyncMock, user: User) -> None:
        """interrupt_before/after must reach RunCreate so v2 clients can set HITL breakpoints."""
        await _dispatch(
            {
                "id": 1,
                "method": "run.start",
                "params": {
                    "assistant_id": "agent",
                    "input": {"x": 1},
                    "interrupt_before": ["node_a"],
                    "interrupt_after": "node_b",
                },
            },
            user,
        )
        request = prepared_run.call_args.args[2]
        assert request.interrupt_before == ["node_a"]
        assert request.interrupt_after == "node_b"

    async def test_run_start_missing_assistant_id_is_invalid(self, prepared_run: AsyncMock, user: User) -> None:
        resp, run_id = await _dispatch({"id": 1, "method": "run.start", "params": {"input": {}}}, user)
        assert resp["type"] == "error"
        assert resp["error"] == "invalid_argument"
        assert run_id is None
        prepared_run.assert_not_called()

    @pytest.mark.parametrize("context", [[], False, 0, ""])
    async def test_run_start_rejects_non_object_context(
        self, prepared_run: AsyncMock, user: User, context: Any
    ) -> None:
        resp, run_id = await _dispatch(
            {"id": 1, "method": "run.start", "params": {"assistant_id": "agent", "context": context}}, user
        )
        assert resp["error"] == "invalid_argument"
        assert run_id is None
        prepared_run.assert_not_called()

    async def test_run_start_forwards_multitask_strategy(self, prepared_run: AsyncMock, user: User) -> None:
        await _dispatch(
            {
                "id": 1,
                "method": "run.start",
                "params": {"assistant_id": "agent", "input": {"x": 1}, "multitaskStrategy": "reject"},
            },
            user,
        )
        assert prepared_run.call_args.args[2].multitask_strategy == "reject"

    async def test_run_start_unknown_multitask_strategy_is_invalid(self, prepared_run: AsyncMock, user: User) -> None:
        resp, _ = await _dispatch(
            {
                "id": 1,
                "method": "run.start",
                "params": {"assistant_id": "agent", "input": {"x": 1}, "multitaskStrategy": "yolo"},
            },
            user,
        )
        assert resp["error"] == "invalid_argument"
        prepared_run.assert_not_called()

    async def test_run_start_on_interrupted_thread_resumes_with_input(
        self, prepared_run: AsyncMock, user: User
    ) -> None:
        """Input sent to an interrupted thread answers the interrupt instead of
        starting a fresh turn that would discard pending tasks."""
        session = AsyncMock()
        session.scalar = AsyncMock(return_value="interrupted")
        await _dispatch(
            {"id": 1, "method": "run.start", "params": {"assistant_id": "agent", "input": {"answer": 42}}},
            user,
            session=session,
        )
        request = prepared_run.call_args.args[2]
        assert request.command == {"resume": {"answer": 42}}
        assert request.input is None

    async def test_run_start_forks_from_configurable_checkpoint_id_without_input(
        self, prepared_run: AsyncMock, user: User
    ) -> None:
        resp, run_id = await _dispatch(
            {
                "id": 1,
                "method": "run.start",
                "params": {"assistant_id": "agent", "config": {"configurable": {"checkpoint_id": _CHECKPOINT_ID}}},
            },
            user,
        )
        assert resp["type"] == "success"
        assert run_id == "run-xyz"
        request = prepared_run.call_args.args[2]
        assert request.checkpoint == {"checkpoint_id": _CHECKPOINT_ID}
        assert request.input is None

    async def test_run_start_forks_with_input(self, prepared_run: AsyncMock, user: User) -> None:
        await _dispatch(
            {
                "id": 1,
                "method": "run.start",
                "params": {
                    "assistant_id": "agent",
                    "input": {"x": 1},
                    "config": {"configurable": {"checkpoint_id": _CHECKPOINT_ID}},
                },
            },
            user,
        )
        request = prepared_run.call_args.args[2]
        assert request.checkpoint == {"checkpoint_id": _CHECKPOINT_ID}
        assert request.input == {"x": 1}

    async def test_run_start_without_checkpoint_id_sets_no_checkpoint(
        self, prepared_run: AsyncMock, user: User
    ) -> None:
        await _dispatch(
            {
                "id": 1,
                "method": "run.start",
                "params": {"assistant_id": "agent", "input": {"x": 1}, "config": {"configurable": {"k": "v"}}},
            },
            user,
        )
        assert prepared_run.call_args.args[2].checkpoint is None

    @pytest.mark.parametrize("checkpoint_id", ["", "   ", "not-a-uuid", 123, ["a"], {"id": "a"}, False])
    async def test_run_start_rejects_invalid_checkpoint_id(
        self, prepared_run: AsyncMock, user: User, checkpoint_id: Any
    ) -> None:
        resp, run_id = await _dispatch(
            {
                "id": 1,
                "method": "run.start",
                "params": {"assistant_id": "agent", "config": {"configurable": {"checkpoint_id": checkpoint_id}}},
            },
            user,
        )
        assert resp["error"] == "invalid_argument"
        assert "checkpoint_id" in resp["message"]
        assert run_id is None
        prepared_run.assert_not_called()

    @pytest.mark.parametrize("config", [None, {}, {"configurable": None}, {"configurable": []}, {"configurable": {}}])
    async def test_run_start_without_input_or_fork_target_is_invalid(
        self, prepared_run: AsyncMock, user: User, config: Any
    ) -> None:
        resp, run_id = await _dispatch(
            {"id": 1, "method": "run.start", "params": {"assistant_id": "agent", "config": config}}, user
        )
        assert resp["error"] == "invalid_argument"
        assert run_id is None
        prepared_run.assert_not_called()


class TestInputRespond:
    async def test_input_respond_resumes_with_command(self, prepared_run: AsyncMock, user: User) -> None:
        resp, run_id = await _dispatch(
            {"id": 2, "method": "input.respond", "params": {"assistant_id": "agent", "response": "yes"}},
            user,
        )
        assert resp["type"] == "success"
        request = prepared_run.call_args.args[2]
        assert request.command == {"resume": "yes"}

    async def test_input_respond_missing_response_is_invalid(self, prepared_run: AsyncMock, user: User) -> None:
        resp, _ = await _dispatch({"id": 2, "method": "input.respond", "params": {"assistant_id": "agent"}}, user)
        assert resp["error"] == "invalid_argument"

    async def test_input_respond_forwards_metadata(self, prepared_run: AsyncMock, user: User) -> None:
        await _dispatch(
            {
                "id": 2,
                "method": "input.respond",
                "params": {"assistant_id": "agent", "response": "yes", "metadata": {"source": "review-ui"}},
            },
            user,
        )
        request = prepared_run.call_args.args[2]
        assert request.metadata == {"source": "review-ui"}

    async def test_input_respond_recovers_assistant_from_thread(self, prepared_run: AsyncMock, user: User) -> None:
        """The stock SDK sends no assistant_id; recover it from the thread's last run."""
        interrupt_id = "a" * 32
        session = AsyncMock()
        session.scalar = AsyncMock(return_value="bound-agent")
        resp, run_id = await _dispatch(
            {"id": 2, "method": "input.respond", "params": {"interrupt_id": interrupt_id, "response": "yes"}},
            user,
            session=session,
        )
        assert resp["type"] == "success"
        request = prepared_run.call_args.args[2]
        assert request.assistant_id == "bound-agent"
        # Targeted resume: id-keyed map so multiple pending interrupts route correctly.
        assert request.command == {"resume": {interrupt_id: "yes"}}

    async def test_input_respond_no_run_to_resume_is_error(self, prepared_run: AsyncMock, user: User) -> None:
        """No assistant_id and no prior run on the thread → on-protocol error, no run started."""
        session = AsyncMock()
        session.scalar = AsyncMock(return_value=None)
        resp, run_id = await _dispatch(
            {"id": 2, "method": "input.respond", "params": {"interrupt_id": "b" * 32, "response": "yes"}},
            user,
            session=session,
        )
        assert resp["error"] == "no_such_run"
        assert run_id is None
        prepared_run.assert_not_called()

    async def test_input_respond_without_interrupt_id_resumes_untargeted(
        self, prepared_run: AsyncMock, user: User
    ) -> None:
        resp, _ = await _dispatch(
            {"id": 2, "method": "input.respond", "params": {"assistant_id": "agent", "response": "yes"}}, user
        )
        assert resp["type"] == "success"
        assert prepared_run.call_args.args[2].command == {"resume": "yes"}

    async def test_input_respond_malformed_interrupt_id_is_no_such_interrupt(
        self, prepared_run: AsyncMock, user: User
    ) -> None:
        """A non-interrupt-shaped id can never target a resume; erroring beats silently
        resuming whatever happens to be pending."""
        resp, run_id = await _dispatch(
            {"id": 2, "method": "input.respond", "params": {"interrupt_id": "garbage", "response": "yes"}}, user
        )
        assert resp["error"] == "no_such_interrupt"
        assert run_id is None
        prepared_run.assert_not_called()

    async def test_input_respond_batch_responses_merge_into_one_resume(
        self, prepared_run: AsyncMock, user: User
    ) -> None:
        """Parallel interrupts resume in a single command via the responses array."""
        id_a, id_b = "a" * 32, "b" * 32
        resp, _ = await _dispatch(
            {
                "id": 2,
                "method": "input.respond",
                "params": {
                    "assistant_id": "agent",
                    "responses": [
                        {"interrupt_id": id_a, "response": {"action": "approve"}},
                        {"interrupt_id": id_b, "response": [{"type": "ignore"}]},
                    ],
                },
            },
            user,
        )
        assert resp["type"] == "success"
        assert prepared_run.call_args.args[2].command == {
            "resume": {id_a: {"action": "approve"}, id_b: [{"type": "ignore"}]}
        }

    async def test_input_respond_empty_batch_is_invalid(self, prepared_run: AsyncMock, user: User) -> None:
        resp, _ = await _dispatch(
            {"id": 2, "method": "input.respond", "params": {"assistant_id": "agent", "responses": []}}, user
        )
        assert resp["error"] == "invalid_argument"
        prepared_run.assert_not_called()


class TestInputRespondCommandFields:
    """update / goto / context ride along with the resume (protocol InputRespondParams)."""

    async def test_input_respond_folds_update_and_goto_into_command(self, prepared_run: AsyncMock, user: User) -> None:
        resp, _ = await _dispatch(
            {
                "id": 2,
                "method": "input.respond",
                "params": {
                    "assistant_id": "agent",
                    "response": "approve",
                    "update": {"approved": True},
                    "goto": "finalize",
                },
            },
            user,
        )
        assert resp["type"] == "success"
        assert prepared_run.call_args.args[2].command == {
            "resume": "approve",
            "update": {"approved": True},
            "goto": "finalize",
        }

    async def test_input_respond_accepts_send_objects_in_goto(self, prepared_run: AsyncMock, user: User) -> None:
        goto = [{"node": "tool", "input": {"call": 1}}, {"node": "summarize"}]
        resp, _ = await _dispatch(
            {"id": 2, "method": "input.respond", "params": {"assistant_id": "agent", "response": 1, "goto": goto}},
            user,
        )
        assert resp["type"] == "success"
        assert prepared_run.call_args.args[2].command["goto"] == goto

    async def test_input_respond_omits_update_and_goto_when_absent(self, prepared_run: AsyncMock, user: User) -> None:
        await _dispatch({"id": 2, "method": "input.respond", "params": {"assistant_id": "agent", "response": 1}}, user)
        assert prepared_run.call_args.args[2].command == {"resume": 1}

    async def test_input_respond_non_object_update_is_invalid(self, prepared_run: AsyncMock, user: User) -> None:
        resp, run_id = await _dispatch(
            {"id": 2, "method": "input.respond", "params": {"assistant_id": "agent", "response": 1, "update": "x"}},
            user,
        )
        assert resp["error"] == "invalid_argument"
        assert run_id is None
        prepared_run.assert_not_called()

    @pytest.mark.parametrize("goto", [42, "", {"input": {}}, {"node": ""}, ["ok", 7]])
    async def test_input_respond_malformed_goto_is_invalid(
        self, prepared_run: AsyncMock, user: User, goto: Any
    ) -> None:
        resp, _ = await _dispatch(
            {"id": 2, "method": "input.respond", "params": {"assistant_id": "agent", "response": 1, "goto": goto}},
            user,
        )
        assert resp["error"] == "invalid_argument"
        prepared_run.assert_not_called()

    async def test_input_respond_forwards_context(self, prepared_run: AsyncMock, user: User) -> None:
        await _dispatch(
            {
                "id": 2,
                "method": "input.respond",
                "params": {"assistant_id": "agent", "response": 1, "context": {"reasoning_effort": "high"}},
            },
            user,
        )
        assert prepared_run.call_args.args[2].context == {"reasoning_effort": "high"}

    async def test_input_respond_omitted_context_is_empty(self, prepared_run: AsyncMock, user: User) -> None:
        await _dispatch({"id": 2, "method": "input.respond", "params": {"assistant_id": "agent", "response": 1}}, user)
        assert prepared_run.call_args.args[2].context == {}

    async def test_input_respond_non_object_context_is_invalid(self, prepared_run: AsyncMock, user: User) -> None:
        resp, _ = await _dispatch(
            {"id": 2, "method": "input.respond", "params": {"assistant_id": "agent", "response": 1, "context": "x"}},
            user,
        )
        assert resp["error"] == "invalid_argument"
        prepared_run.assert_not_called()


class TestUnknownParamKeys:
    """Keys outside the handler's declared set are logged, never dropped in silence."""

    @pytest.mark.parametrize(
        ("method", "params"),
        [
            ("run.start", {"assistant_id": "agent", "input": {}, "webhook": "https://x", "durability": "sync"}),
            ("input.respond", {"assistant_id": "agent", "response": 1, "webhook": "https://x", "durability": "sync"}),
        ],
    )
    async def test_unknown_keys_are_logged_with_names(
        self, prepared_run: AsyncMock, user: User, monkeypatch: pytest.MonkeyPatch, method: str, params: dict
    ) -> None:
        warning = MagicMock()
        monkeypatch.setattr(cmd.logger, "warning", warning)
        resp, _ = await _dispatch({"id": 1, "method": method, "params": params}, user)
        assert resp["type"] == "success"
        warning.assert_called_once()
        assert warning.call_args.kwargs == {"method": method, "keys": ["durability", "webhook"]}

    async def test_declared_keys_are_not_logged(
        self, prepared_run: AsyncMock, user: User, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        warning = MagicMock()
        monkeypatch.setattr(cmd.logger, "warning", warning)
        await _dispatch(
            {
                "id": 1,
                "method": "input.respond",
                "params": {"interrupt_id": "a" * 32, "namespace": [], "response": 1, "assistant_id": "agent"},
            },
            user,
        )
        warning.assert_not_called()


class TestErrors:
    async def test_unknown_method_is_unknown_command(self, user: User) -> None:
        resp, run_id = await _dispatch({"id": 3, "method": "agent.getTree", "params": {}}, user)
        assert resp["error"] == "unknown_command"
        assert run_id is None

    async def test_unexpected_exception_wraps_as_unknown_error(
        self, monkeypatch: pytest.MonkeyPatch, user: User
    ) -> None:
        """A non-HTTP, non-validation crash must stay an on-protocol envelope, not a 500."""

        async def boom(*_a: Any, **_k: Any) -> None:
            raise RuntimeError("db exploded")

        monkeypatch.setattr(cmd, "_prepare_run", boom)
        resp, run_id = await _dispatch(
            {"id": 9, "method": "run.start", "params": {"assistant_id": "x", "input": {}}}, user
        )
        assert resp["type"] == "error"
        assert resp["error"] == "unknown_error"
        assert run_id is None

    async def test_non_integer_id_is_invalid(self, user: User) -> None:
        resp, _ = await _dispatch({"id": "x", "method": "run.start", "params": {}}, user)
        assert resp == {"type": "error", "id": None, "error": "invalid_argument", "message": resp["message"]}

    async def test_non_dict_params_is_invalid(self, user: User) -> None:
        resp, _ = await _dispatch({"id": 1, "method": "run.start", "params": "nope"}, user)
        assert resp["error"] == "invalid_argument"

    async def test_prepare_http_404_maps_to_protocol_error(self, monkeypatch: pytest.MonkeyPatch, user: User) -> None:
        """An HTTPException from run prep returns an on-protocol error, not FastAPI's detail."""
        from fastapi import HTTPException

        async def boom(*_a: Any, **_k: Any) -> None:
            raise HTTPException(404, "Assistant 'x' not found")

        monkeypatch.setattr(cmd, "_prepare_run", boom)
        resp, run_id = await _dispatch(
            {"id": 5, "method": "run.start", "params": {"assistant_id": "x", "input": {}}}, user
        )
        assert resp == {"type": "error", "id": 5, "error": "no_such_run", "message": "Assistant 'x' not found"}
        assert run_id is None

    async def test_prepare_http_403_maps_to_permission_denied(
        self, monkeypatch: pytest.MonkeyPatch, user: User
    ) -> None:
        from fastapi import HTTPException

        async def boom(*_a: Any, **_k: Any) -> None:
            raise HTTPException(403, "nope")

        monkeypatch.setattr(cmd, "_prepare_run", boom)
        resp, _ = await _dispatch({"id": 6, "method": "run.start", "params": {"assistant_id": "x", "input": {}}}, user)
        assert resp["error"] == "permission_denied"

    async def test_malformed_runcreate_params_map_to_invalid_argument(self, user: User) -> None:
        """RunCreate validation failure (no input/command/checkpoint) is on-protocol."""
        resp, run_id = await _dispatch({"id": 7, "method": "run.start", "params": {"assistant_id": "x"}}, user)
        assert resp["type"] == "error"
        assert resp["error"] == "invalid_argument"
        assert run_id is None


class TestRunStartInterruptSettle:
    """run.start's interrupt classification must tolerate the event-before-commit race:
    the interrupt reaches the client before finalize commits thread='interrupted'."""

    def _settle_session(self, statuses: list[str | None]) -> Any:
        """Replacement for _get_session_maker: each fresh session's scalar returns
        the next status in sequence (the last one repeats)."""
        seq = list(statuses)

        def _new_ctx() -> Any:
            fresh = AsyncMock()
            fresh.scalar = AsyncMock(return_value=seq.pop(0) if len(seq) > 1 else seq[0])
            ctx = MagicMock()
            ctx.__aenter__ = AsyncMock(return_value=fresh)
            ctx.__aexit__ = AsyncMock(return_value=False)
            return ctx

        def _get_maker() -> Any:
            return lambda: _new_ctx()

        return _get_maker

    async def test_answer_racing_finalize_commit_still_resumes(
        self, prepared_run: AsyncMock, user: User, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Request session: thread 'busy' (finalize not committed yet), one in-flight run.
        session = AsyncMock()
        session.scalar = AsyncMock(side_effect=["busy", "run-in-flight", "t1"])
        monkeypatch.setattr(cmd, "_RESUME_SETTLE_INTERVAL_SECONDS", 0)
        monkeypatch.setattr(cmd, "_get_session_maker", self._settle_session(["busy", "interrupted"]))

        await _dispatch(
            {"id": 1, "method": "run.start", "params": {"assistant_id": "agent", "input": {"answer": 42}}},
            user,
            session=session,
        )

        # The settle poll saw the commit land: the input is a resume, not a fresh turn.
        request = prepared_run.call_args.args[2]
        assert request.command == {"resume": {"answer": 42}}
        assert request.input is None

    async def test_genuine_double_text_stays_fresh_input(
        self, prepared_run: AsyncMock, user: User, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        session = AsyncMock()
        session.scalar = AsyncMock(side_effect=["busy", "run-in-flight", "t1"])
        monkeypatch.setattr(cmd, "_RESUME_SETTLE_INTERVAL_SECONDS", 0)
        monkeypatch.setattr(cmd, "_get_session_maker", self._settle_session(["busy"]))

        await _dispatch(
            {"id": 1, "method": "run.start", "params": {"assistant_id": "agent", "input": {"q": "hi"}}},
            user,
            session=session,
        )

        request = prepared_run.call_args.args[2]
        assert request.command is None
        assert request.input == {"q": "hi"}

    async def test_no_in_flight_run_skips_the_poll(self, prepared_run: AsyncMock, user: User) -> None:
        # Idle thread: no interrupt can be in flight, so no settle latency is added.
        session = AsyncMock()
        session.scalar = AsyncMock(side_effect=["idle", None, "t1"])

        await _dispatch(
            {"id": 1, "method": "run.start", "params": {"assistant_id": "agent", "input": {"q": "hi"}}},
            user,
            session=session,
        )

        request = prepared_run.call_args.args[2]
        assert request.input == {"q": "hi"}


class TestCommandAuthorization:
    async def test_run_start_dispatches_create_run_with_the_run_fields(
        self, prepared_run: AsyncMock, user: User, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        handle_event = AsyncMock(return_value=None)
        monkeypatch.setattr(run_preparation, "handle_event", handle_event)

        await _dispatch({"id": 1, "method": "run.start", "params": {"assistant_id": "agent", "input": {}}}, user)

        create_ctx, create_value = handle_event.await_args_list[0].args
        assert (create_ctx.resource, create_ctx.action) == ("threads", "create_run")
        assert create_value["assistant_id"] == "agent"
        assert create_value["thread_id"] == "t1"
        read_ctx, read_value = handle_event.await_args_list[1].args
        assert (read_ctx.resource, read_ctx.action) == ("assistants", "read")
        assert read_value == {"assistant_id": "agent"}

    @pytest.mark.parametrize("method", ["run.start", "input.respond"])
    async def test_denied_command_returns_permission_denied_and_prepares_no_run(
        self, prepared_run: AsyncMock, user: User, monkeypatch: pytest.MonkeyPatch, method: str
    ) -> None:
        monkeypatch.setattr(run_preparation, "handle_event", AsyncMock(side_effect=HTTPException(403, "Forbidden")))
        params = {"assistant_id": "agent", "input": {}} if method == "run.start" else {"response": "ok"}
        monkeypatch.setattr(cmd, "_thread_assistant_id", AsyncMock(return_value="agent"))

        resp, run_id = await _dispatch({"id": 1, "method": method, "params": params}, user)

        assert resp["type"] == "error"
        assert resp["error"] == "permission_denied"
        assert run_id is None
        prepared_run.assert_not_awaited()
