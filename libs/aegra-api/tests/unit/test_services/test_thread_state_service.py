"""Unit tests for ThreadStateService."""

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, convert_to_messages

from aegra_api.core.serializers.langgraph import with_message_roles
from aegra_api.models.runs import Run, RunCreate
from aegra_api.services.thread_state_service import ThreadStateService, ThreadValues
from tests.fixtures.langgraph import make_interrupt, make_snapshot, make_task

TEST_INTERRUPT_ID = "5a2c7e24fdc253a5c72d91717e662021"


def test_convert_snapshot_to_thread_state_basic():
    service = ThreadStateService()
    default_interrupt = make_interrupt(interrupt_id=TEST_INTERRUPT_ID)
    snapshot = make_snapshot(
        {},
        {"configurable": {"checkpoint_id": "checkpoint-1", "checkpoint_ns": ""}},
        created_at="2024-01-01T00:00:00Z",
        next_nodes=("node_1",),
        metadata={
            "step": 0,
            "user_id": "anonymous",
            "user_display_name": "Anonymous User",
        },
        tasks=(make_task(interrupts=(default_interrupt,)),),
        interrupts=(default_interrupt,),
    )

    result = service.convert_snapshot_to_thread_state(snapshot, "thread-123")

    assert result.values == {}
    assert result.next == ["node_1"]
    assert result.metadata["user_id"] == "anonymous"
    assert result.created_at == datetime(2024, 1, 1, tzinfo=UTC)
    assert result.checkpoint.checkpoint_id == "checkpoint-1"
    assert result.checkpoint.checkpoint_ns == ""
    assert result.checkpoint.thread_id == "thread-123"
    assert result.parent_checkpoint is None
    assert result.checkpoint_id == "checkpoint-1"
    assert result.parent_checkpoint_id is None

    assert len(result.tasks) == 1
    task = result.tasks[0]
    assert task["id"] == "task-1"
    assert task["name"] == "node_1"
    assert task["state"] is None
    assert task["interrupts"] == [{"value": "Provide value:", "id": TEST_INTERRUPT_ID}]

    assert result.interrupts == [{"value": "Provide value:", "id": TEST_INTERRUPT_ID}]


@pytest.mark.parametrize("output", [0, [], False, "hello", [1, 2]])
def test_run_serializes_non_object_output(output: Any) -> None:
    run = Run.model_construct(output=output)
    assert run.model_dump(mode="json", include={"output"}, warnings="error") == {"output": output}


@pytest.mark.parametrize(
    "message", [HumanMessage(content="hi"), SystemMessage(content="hi"), ToolMessage(content="hi", tool_call_id="1")]
)
def test_message_roles_round_trip(message: HumanMessage | SystemMessage | ToolMessage) -> None:
    response = with_message_roles({"messages": [message]})
    request = RunCreate(assistant_id="a", input=response)
    assert convert_to_messages(request.input["messages"]) == [message]
    assert response["messages"][0]["type"] == message.type


def test_message_roles_preserve_repeated_write_envelopes() -> None:
    first = AIMessage(content="first").model_dump()
    second = AIMessage(content="second").model_dump()
    writes = {"$writes": [[first], [second]]}

    response = with_message_roles({"messages": writes})

    assert response["messages"] == {"$writes": [[{**first, "role": "ai"}], [{**second, "role": "ai"}]]}
    assert "role" not in first
    assert writes["$writes"] == [[first], [second]]


def test_snapshot_message_roles_preserve_custom_values() -> None:
    human = HumanMessage(content="hello", id="human-1")
    tool = ToolMessage(content="result", tool_call_id="call-1").model_dump()
    custom = {"content": "graph item", "type": "custom"}
    preserved = {**human.model_dump(), "role": "user"}
    values = {"messages": [human, tool, custom, preserved], "nested": {"messages": [custom]}}
    snapshot = make_snapshot(values, {"configurable": {}})

    result = ThreadStateService().convert_snapshot_to_thread_state(snapshot, "thread-123")

    cached = ThreadStateService().extract_thread_values(snapshot, "thread-123")
    assert "role" not in cached.values["messages"][0]
    assert with_message_roles(result.values) == {
        "messages": [
            {**human.model_dump(), "role": "human"},
            {**tool, "role": "tool"},
            custom,
            preserved,
        ],
        "nested": {"messages": [custom]},
    }
    assert values["messages"][0] is human
    assert "role" not in tool


def test_convert_snapshot_to_thread_state_subgraphs_recurses():
    service = ThreadStateService()

    child_interrupt = make_interrupt(interrupt_id="child-interrupt")
    child_task = make_task(
        id="child-task",
        name="subgraph_node",
        path=("subgraph_node",),
        interrupts=(child_interrupt,),
        state=None,
    )
    child_snapshot = make_snapshot(
        {"foo": "Initial subgraph value."},
        {
            "configurable": {
                "checkpoint_id": "checkpoint-child",
                "checkpoint_ns": "child",
            }
        },
        created_at="2025-11-10T16:53:21.706336Z",
        next_nodes=("subgraph_node",),
        metadata={"step": 1, "user_id": "anonymous"},
        parent_config={
            "configurable": {
                "checkpoint_id": "checkpoint-parent",
                "checkpoint_ns": "child",
            }
        },
        tasks=(child_task,),
        interrupts=(child_interrupt,),
    )

    top_interrupt = make_interrupt(interrupt_id="top-interrupt")
    top_task = make_task(
        id="top-task",
        interrupts=(top_interrupt,),
        state=child_snapshot,
    )
    snapshot = make_snapshot(
        {},
        {
            "configurable": {
                "checkpoint_id": "checkpoint-1",
                "checkpoint_ns": "",
            }
        },
        created_at="2025-11-10T16:53:21.701708Z",
        next_nodes=("node_1",),
        metadata={"step": 0, "user_id": "anonymous"},
        tasks=(top_task,),
        interrupts=(top_interrupt,),
    )

    result = service.convert_snapshot_to_thread_state(snapshot, "thread-123", subgraphs=True)

    nested_state = result.tasks[0]["state"]
    assert nested_state.values == {"foo": "Initial subgraph value."}
    assert nested_state.next == ["subgraph_node"]
    assert nested_state.checkpoint.checkpoint_id == "checkpoint-child"
    assert nested_state.checkpoint.checkpoint_ns == "child"
    assert nested_state.parent_checkpoint is not None
    assert nested_state.parent_checkpoint.checkpoint_id == "checkpoint-parent"
    assert nested_state.interrupts == [{"value": "Provide value:", "id": "child-interrupt"}]


def test_convert_snapshots_to_thread_states_skips_failures():
    service = ThreadStateService()

    snapshots = ["good", "bad"]

    with patch.object(
        service,
        "convert_snapshot_to_thread_state",
        side_effect=["converted", Exception("boom")],
    ) as mock_convert:
        result = service.convert_snapshots_to_thread_states(snapshots, "thread-123")

    assert result == ["converted"]
    assert mock_convert.call_count == 2


class TestExtractThreadValues:
    def test_matches_the_state_endpoint_values_and_keys_interrupts_by_task(self) -> None:
        service = ThreadStateService()
        interrupt = make_interrupt(value="approve?", interrupt_id="int-1")
        snapshot = make_snapshot(
            {"messages": [{"type": "human", "content": "hi"}]},
            {"configurable": {"checkpoint_id": "cp-1", "checkpoint_ns": ""}},
            tasks=(
                make_task(id="task-a", interrupts=(interrupt,)),
                make_task(id="task-b", name="node_2", interrupts=()),
            ),
            interrupts=(interrupt,),
        )

        result = service.extract_thread_values(snapshot, "thread-1")

        state = service.convert_snapshot_to_thread_state(snapshot, "thread-1").model_dump(mode="json")
        assert result.values == state["values"]
        assert result.interrupts == {"task-a": [{"value": "approve?", "id": "int-1"}]}
        assert result.checkpoint_id == "cp-1"

    def test_empty_state_has_no_values_interrupts_or_checkpoint(self) -> None:
        service = ThreadStateService()

        result = service.extract_thread_values(make_snapshot({}, {}), "thread-1")

        assert result == ThreadValues(values={}, interrupts={}, checkpoint_id=None)

    def test_raises_for_a_state_the_state_endpoint_cannot_return(self) -> None:
        service = ThreadStateService()

        with pytest.raises(ValueError):
            service.extract_thread_values(make_snapshot("scalar-root", {}), "thread-1")


class TestReadThreadValues:
    async def test_reads_the_latest_checkpoint_with_the_given_config(self) -> None:
        service = ThreadStateService()
        graph = MagicMock()
        graph.aget_state = AsyncMock(
            return_value=make_snapshot({"count": 1}, {"configurable": {"checkpoint_id": "cp"}})
        )
        config = {"configurable": {"thread_id": "thread-1"}}

        result = await service.read_thread_values(graph, config, "thread-1")

        assert result == ThreadValues(values={"count": 1}, interrupts={}, checkpoint_id="cp")
        graph.aget_state.assert_awaited_once_with(config)

    @pytest.mark.parametrize(
        "error",
        [ValueError("No checkpointer set"), psycopg.OperationalError("down"), RuntimeError("pool closed")],
    )
    async def test_returns_none_when_the_checkpoint_cannot_be_read(self, error: Exception) -> None:
        service = ThreadStateService()
        graph = MagicMock()
        graph.aget_state = AsyncMock(side_effect=error)

        assert await service.read_thread_values(graph, {}, "thread-1") is None

    async def test_returns_none_when_a_custom_checkpointer_raises_its_own_error(self) -> None:
        class CheckpointerDown(Exception):
            pass

        service = ThreadStateService()
        graph = MagicMock()
        graph.aget_state = AsyncMock(side_effect=CheckpointerDown("down"))

        assert await service.read_thread_values(graph, {}, "thread-1") is None

    async def test_returns_none_when_the_state_cannot_be_converted(self) -> None:
        service = ThreadStateService()
        graph = MagicMock()
        graph.aget_state = AsyncMock(return_value=make_snapshot("scalar-root", {}))

        assert await service.read_thread_values(graph, {}, "thread-1") is None

    async def test_does_not_log_state_payloads(self) -> None:
        service = ThreadStateService()
        graph = MagicMock()
        graph.aget_state = AsyncMock(side_effect=ValueError("secret-payload"))

        with patch("aegra_api.services.thread_state_service.logger") as mock_logger:
            await service.read_thread_values(graph, {}, "thread-1")

        logged = str(mock_logger.warning.call_args)
        assert "secret-payload" not in logged
        assert mock_logger.warning.call_args.kwargs == {"thread_id": "thread-1", "error": "ValueError"}
