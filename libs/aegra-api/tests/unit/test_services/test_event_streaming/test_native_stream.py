"""Tests for the astream v2 protocol producer (forwarding + message unwrap)."""

from __future__ import annotations

import itertools
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph

from aegra_api.models.runs import Durability
from aegra_api.services.event_streaming.native_stream import (
    stream_protocol_events,
    unwrap_message_event,
)


class _FakeGraph:
    def __init__(self, parts: list[Any]) -> None:
        self._parts = parts
        self.calls: list[dict[str, Any]] = []

    async def astream(self, input_data: Any, config: Any, **kwargs: Any) -> AsyncIterator[Any]:
        self.calls.append({"input": input_data, "config": config, **kwargs})
        for part in self._parts:
            yield part


def _part(method: str, data: Any, *, namespace: list[str] | None = None, interrupts: Any = None) -> dict[str, Any]:
    part: dict[str, Any] = {"type": method, "ns": tuple(namespace or []), "data": data}
    if interrupts is not None:
        part["interrupts"] = interrupts
    return part


class TestUnwrapMessageEvent:
    def test_unwraps_event_meta_tuple(self) -> None:
        """Message data arrives as [event_dict, metadata]; element 0 is the event."""
        data = [{"event": "content-block-delta", "index": 0, "delta": {"type": "text-delta", "text": "hi"}}, {"m": 1}]
        assert unwrap_message_event(data) == {
            "event": "content-block-delta",
            "index": 0,
            "delta": {"type": "text-delta", "text": "hi"},
        }

    def test_bare_event_dict_passes_through(self) -> None:
        data = {"event": "message-start", "id": "m1"}
        assert unwrap_message_event(data) == data

    def test_non_event_tuple_returns_none(self) -> None:
        assert unwrap_message_event([{"no_event_key": 1}, {}]) is None

    def test_non_message_shape_returns_none(self) -> None:
        assert unwrap_message_event("nonsense") is None


@pytest.mark.asyncio
class TestStreamProtocolEvents:
    async def test_drives_astream_v2_and_forwards_method_event_pairs(self) -> None:
        parts = [
            _part("values", {"messages": []}),
            _part("messages", [{"event": "message-start", "id": "m1"}, {}]),
        ]
        graph = _FakeGraph(parts)

        out: list[tuple[str, Any]] = []
        async for method, payload in stream_protocol_events(graph=graph, input_data={"x": 1}, config={"c": 2}):
            out.append((method, payload))

        assert graph.calls[0]["version"] == "v2"
        assert graph.calls[0]["subgraphs"] is True
        assert "messages" in graph.calls[0]["stream_mode"]
        assert graph.calls[0]["config"]["configurable"]["__pregel_stream_messages_v2"] is True
        assert out[0][0] == "values"
        assert out[0][1]["params"]["data"] == {"messages": []}
        assert out[1][0] == "messages"
        assert out[1][1]["params"]["data"] == {"event": "message-start", "id": "m1"}

    async def test_message_metadata_sets_data_run_id_and_params_node(self) -> None:
        """The SDK keys messages by node and run_id, so both must leave the producer."""
        start = {"event": "message-start", "role": "ai", "id": "m1"}
        graph = _FakeGraph([_part("messages", [start, {"run_id": "r-1", "langgraph_node": "model", "other": 1}])])

        out = [pair async for pair in stream_protocol_events(graph=graph, input_data={}, config={})]

        params = out[0][1]["params"]
        assert params["data"] == {**start, "run_id": "r-1"}
        assert params["node"] == "model"
        assert params["namespace"] == []

    async def test_non_string_run_id_is_stringified(self) -> None:
        run_id = uuid.uuid4()
        graph = _FakeGraph([_part("messages", [{"event": "message-finish"}, {"run_id": run_id}])])

        out = [pair async for pair in stream_protocol_events(graph=graph, input_data={}, config={})]

        assert out[0][1]["params"]["data"] == {"event": "message-finish", "run_id": str(run_id)}
        assert "node" not in out[0][1]["params"]

    @pytest.mark.parametrize(
        "data",
        [
            [{"event": "message-start", "id": "m1"}, {}],
            [{"event": "message-start", "id": "m1"}, None],
            [{"event": "message-start", "id": "m1"}, "not-a-mapping"],
            [{"event": "message-start", "id": "m1"}, {"run_id": None, "langgraph_node": ""}],
            [{"event": "message-start", "id": "m1"}, {"langgraph_node": 7}],
            {"event": "message-start", "id": "m1"},
        ],
    )
    async def test_missing_or_malformed_metadata_keeps_the_plain_shape(self, data: Any) -> None:
        graph = _FakeGraph([_part("messages", data)])

        out = [pair async for pair in stream_protocol_events(graph=graph, input_data={}, config={})]

        params = out[0][1]["params"]
        assert params["data"] == {"event": "message-start", "id": "m1"}
        assert "node" not in params

    async def test_skips_non_mapping_parts(self) -> None:
        graph = _FakeGraph(["nonsense", _part("values", {"a": 1})])
        out = [pair async for pair in stream_protocol_events(graph=graph, input_data={}, config={})]
        assert len(out) == 1
        assert out[0][0] == "values"

    async def test_drops_unreconstructable_message_events(self) -> None:
        """A messages part whose data isn't an event tuple/dict is dropped, not forwarded raw."""
        graph = _FakeGraph([_part("messages", [{"no_event": 1}, {}])])
        out = [pair async for pair in stream_protocol_events(graph=graph, input_data={}, config={})]
        assert out == []

    async def test_converts_message_chunks_when_protocol_events_are_absent(self) -> None:
        """Public astream messages mode yields chunks; the producer still emits content blocks."""
        graph = _FakeGraph(
            [
                _part(
                    "messages",
                    [
                        AIMessageChunk(content="Hi", id="m1"),
                        {
                            "run_id": "r-1",
                            "langgraph_node": "model",
                            "langgraph_checkpoint_ns": "model:task-1",
                        },
                    ],
                ),
                _part("tasks", {"id": "task-1", "name": "model", "result": {}}),
            ]
        )
        out = [pair async for pair in stream_protocol_events(graph=graph, input_data={}, config={})]
        kinds = [payload["params"]["data"]["event"] for method, payload in out if method == "messages"]
        assert kinds[0] == "message-start"
        assert "content-block-delta" in kinds
        assert kinds[-1] == "message-finish"
        assert out[0][1]["params"]["node"] == "model"

    async def test_unrelated_updates_do_not_close_an_open_chunk_run(self) -> None:
        """A parallel node finishing must not end another node's in-flight message."""
        graph = _FakeGraph(
            [
                _part(
                    "messages",
                    [
                        AIMessageChunk(content="Hi", id="m1"),
                        {
                            "run_id": "r-1",
                            "langgraph_node": "model_a",
                            "langgraph_checkpoint_ns": "model_a:task-a",
                        },
                    ],
                ),
                _part("updates", {"model_b": {"messages": []}}),
                _part("tasks", {"id": "task-b", "name": "model_b", "result": {}}),
                _part(
                    "messages",
                    [
                        AIMessageChunk(content=" there", id="m1"),
                        {
                            "run_id": "r-1",
                            "langgraph_node": "model_a",
                            "langgraph_checkpoint_ns": "model_a:task-a",
                        },
                    ],
                ),
                _part("tasks", {"id": "task-a", "name": "model_a", "result": {}}),
            ]
        )
        out = [pair async for pair in stream_protocol_events(graph=graph, input_data={}, config={})]
        kinds = [payload["params"]["data"]["event"] for method, payload in out if method == "messages"]
        assert kinds.count("message-start") == 1
        assert kinds[-1] == "message-finish"
        finish_at = next(
            i
            for i, (method, payload) in enumerate(out)
            if method == "messages" and payload["params"]["data"]["event"] == "message-finish"
        )
        second_delta_at = next(
            i
            for i, (method, payload) in enumerate(out)
            if method == "messages"
            and payload["params"]["data"].get("event") == "content-block-delta"
            and payload["params"]["data"].get("delta", {}).get("text") == " there"
        )
        assert second_delta_at < finish_at

    async def test_sibling_send_task_result_does_not_close_the_other_chunk_run(self) -> None:
        """Two Send invocations of one node must finish independently by task id."""
        graph = _FakeGraph(
            [
                _part(
                    "messages",
                    [
                        AIMessageChunk(content="A", id="ma"),
                        {
                            "run_id": "r-a",
                            "langgraph_node": "model",
                            "langgraph_checkpoint_ns": "model:task-a",
                        },
                    ],
                ),
                _part(
                    "messages",
                    [
                        AIMessageChunk(content="B", id="mb"),
                        {
                            "run_id": "r-b",
                            "langgraph_node": "model",
                            "langgraph_checkpoint_ns": "model:task-b",
                        },
                    ],
                ),
                _part("tasks", {"id": "task-a", "name": "model", "result": {}}),
                _part(
                    "messages",
                    [
                        AIMessageChunk(content="B2", id="mb"),
                        {
                            "run_id": "r-b",
                            "langgraph_node": "model",
                            "langgraph_checkpoint_ns": "model:task-b",
                        },
                    ],
                ),
                _part("tasks", {"id": "task-b", "name": "model", "result": {}}),
            ]
        )
        out = [pair async for pair in stream_protocol_events(graph=graph, input_data={}, config={})]
        starts = [
            payload["params"]["data"]
            for method, payload in out
            if method == "messages" and payload["params"]["data"]["event"] == "message-start"
        ]
        finishes = [
            payload["params"]["data"]
            for method, payload in out
            if method == "messages" and payload["params"]["data"]["event"] == "message-finish"
        ]
        assert [event.get("id") for event in starts] == ["ma", "mb"]
        assert [event.get("run_id") for event in finishes] == ["r-a", "r-b"]
        b_finish_at = next(
            i
            for i, (method, payload) in enumerate(out)
            if method == "messages"
            and payload["params"]["data"].get("event") == "message-finish"
            and payload["params"]["data"].get("run_id") == "r-b"
        )
        b2_delta_at = next(
            i
            for i, (method, payload) in enumerate(out)
            if method == "messages"
            and payload["params"]["data"].get("event") == "content-block-delta"
            and payload["params"]["data"].get("delta", {}).get("text") == "B2"
        )
        assert b2_delta_at < b_finish_at

    async def test_serializes_state_messages_on_values(self) -> None:
        graph = _FakeGraph([_part("values", {"messages": [HumanMessage(content="hi", id="m1")]})])
        out = [pair async for pair in stream_protocol_events(graph=graph, input_data={}, config={})]
        message = out[0][1]["params"]["data"]["messages"][0]
        assert isinstance(message, dict)
        assert message["type"] == "human"
        assert message["content"] == "hi"
        assert message["id"] == "m1"

    async def test_tasks_are_forwarded_and_drive_subgraph_lifecycle(self) -> None:
        ns = ["sub:task-1"]
        graph = _FakeGraph(
            [
                _part("tasks", {"id": "task-1", "name": "sub"}, namespace=[]),
                _part("tasks", {"id": "inner", "name": "model"}, namespace=ns),
                _part("tasks", {"id": "task-1", "name": "sub", "result": {}}, namespace=[]),
            ]
        )
        out = [pair async for pair in stream_protocol_events(graph=graph, input_data={}, config={})]
        assert [method for method, _event in out] == ["tasks", "lifecycle", "tasks", "lifecycle", "tasks"]
        lifecycle = [payload for method, payload in out if method == "lifecycle"]
        assert lifecycle[0]["params"]["data"]["event"] == "started"
        assert lifecycle[0]["params"]["data"]["namespace"] == ns
        assert lifecycle[1]["params"]["data"]["event"] == "completed"
        tasks = [payload for method, payload in out if method == "tasks"]
        assert [payload["params"]["data"]["id"] for payload in tasks] == ["task-1", "inner", "task-1"]

    async def test_named_subagent_lifecycle_keeps_agent_name_and_tool_cause(self) -> None:
        ns = ["tools:task-1"]
        graph = _FakeGraph(
            [
                _part(
                    "tasks",
                    {
                        "id": "task-1",
                        "name": "tools",
                        "input": {"tool_call": {"id": "call-9", "name": "research"}},
                    },
                    namespace=[],
                ),
                _part(
                    "tasks",
                    {"id": "inner", "name": "model", "metadata": {"lc_agent_name": "researcher"}},
                    namespace=ns,
                ),
                _part("tasks", {"id": "task-1", "name": "tools", "result": {}}, namespace=[]),
            ]
        )
        out = [pair async for pair in stream_protocol_events(graph=graph, input_data={}, config={})]
        started = next(payload["params"]["data"] for method, payload in out if method == "lifecycle")
        assert started["graph_name"] == "researcher"
        assert started["cause"] == {"type": "toolCall", "tool_call_id": "call-9"}

    @pytest.mark.parametrize("mode", ["sync", "async", "exit"])
    async def test_forwards_durability_to_astream(self, mode: Durability) -> None:
        graph = _FakeGraph([_part("values", {"a": 1})])
        out = [pair async for pair in stream_protocol_events(graph=graph, input_data={}, config={}, durability=mode)]
        assert out
        assert graph.calls[0]["durability"] == mode

    async def test_omits_durability_when_unset(self) -> None:
        graph = _FakeGraph([_part("values", {"a": 1})])
        out = [pair async for pair in stream_protocol_events(graph=graph, input_data={}, config={})]
        assert out
        assert "durability" not in graph.calls[0]

    async def test_real_graph_emits_content_block_messages_with_node_and_run_id(self) -> None:
        model = GenericFakeChatModel(messages=itertools.cycle([AIMessage(content="Hello there")]))

        async def call_model(state: MessagesState) -> dict[str, Any]:
            return {"messages": [await model.ainvoke(state["messages"])]}

        builder = StateGraph(MessagesState)
        builder.add_node("model", call_model)
        builder.add_edge(START, "model")
        graph = builder.compile(checkpointer=InMemorySaver())

        out = [
            pair
            async for pair in stream_protocol_events(
                graph=graph,
                input_data={"messages": [("user", "hi")]},
                config={"configurable": {"thread_id": "t1"}},
            )
        ]
        messages = [payload for method, payload in out if method == "messages"]
        assert messages[0]["params"]["data"]["event"] == "message-start"
        assert all(payload["params"]["node"] == "model" for payload in messages)
        assert all(payload["params"]["data"].get("run_id") for payload in messages)
        values = [payload["params"]["data"] for method, payload in out if method == "values"]
        assert values
        assert all(isinstance(message, dict) for snapshot in values for message in snapshot.get("messages", []))
        assert any(method == "tasks" for method, _payload in out)
