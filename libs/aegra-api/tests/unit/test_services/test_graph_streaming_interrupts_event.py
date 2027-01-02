"""The legacy producer announces which interrupts a resume answers, as the Agent Server does."""

from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import MagicMock

import pytest
from langgraph.types import Command

from aegra_api.services.graph_streaming import stream_graph_events

_INTERRUPT_A = "a" * 32
_INTERRUPT_B = "b" * 32


async def _first_events(input_data: Any, count: int = 2) -> list[tuple[str, Any]]:
    graph = MagicMock()

    async def astream_events(*_args: Any, **_kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        if False:
            yield {}

    graph.astream_events = astream_events
    graph.get_context_jsonschema = MagicMock(return_value={})
    config = {"configurable": {"run_id": "run-1"}, "metadata": {"run_attempt": 1}}
    events: list[tuple[str, Any]] = []
    async for event in stream_graph_events(graph, input_data, config, stream_mode=["events"]):
        events.append(event)
        if len(events) == count:
            break
    return events


@pytest.mark.asyncio
async def test_resume_keyed_by_interrupt_id_is_announced_after_metadata() -> None:
    events = await _first_events(Command(resume={_INTERRUPT_B: "no", _INTERRUPT_A: "yes"}))

    assert events == [
        ("metadata", {"run_id": "run-1", "attempt": 1}),
        ("interrupts", {"run_id": "run-1", "answered": [_INTERRUPT_A, _INTERRUPT_B]}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "input_data",
    [
        {"messages": []},
        Command(resume="yes"),
        Command(resume={"approved": True}),
        Command(resume={}),
        Command(update={"x": 1}),
    ],
)
async def test_other_inputs_send_no_interrupts_event(input_data: Any) -> None:
    events = await _first_events(input_data, count=1)

    assert events == [("metadata", {"run_id": "run-1", "attempt": 1})]
    assert [name for name, _ in await _first_events(input_data, count=5)].count("interrupts") == 0
