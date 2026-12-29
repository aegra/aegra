"""The example agents fill `{system_time}` in a caller-set system prompt and leave other braces literal."""

import importlib
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, tzinfo
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

EXAMPLES_DIR = Path(__file__).resolve().parents[5] / "examples"
EXAMPLE_PACKAGES = {"react_agent", "react_agent_hitl", "subgraph_agent"}
FROZEN_NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)

# (graph module, node function, prompts module)
NODES = [
    ("react_agent.graph", "call_model", "react_agent.prompts"),
    ("react_agent_hitl.graph", "call_model", "react_agent_hitl.prompts"),
    ("subgraph_agent.graph", "no_stream", "react_agent.prompts"),
]


class FrozenDatetime:
    @staticmethod
    def now(tz: tzinfo | None = None) -> datetime:
        return FROZEN_NOW.astimezone(tz)


class RecordingModel:
    def __init__(self) -> None:
        self.messages: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> "RecordingModel":
        return self

    def with_config(self, config: dict[str, Any]) -> "RecordingModel":
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.messages = messages
        return AIMessage(content="ok")


@pytest.fixture
def examples_on_path(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.syspath_prepend(str(EXAMPLES_DIR))
    monkeypatch.delenv("SYSTEM_PROMPT", raising=False)
    yield
    for name in [name for name in sys.modules if name.split(".")[0] in EXAMPLE_PACKAGES]:
        del sys.modules[name]


async def _system_content(
    monkeypatch: pytest.MonkeyPatch, graph_module: ModuleType, node: str, system_prompt: str | None
) -> str:
    model = RecordingModel()

    def load_chat_model(fully_specified_name: str) -> RecordingModel:
        return model

    monkeypatch.setattr(graph_module, "load_chat_model", load_chat_model)
    monkeypatch.setattr(graph_module, "datetime", FrozenDatetime)
    context = graph_module.Context() if system_prompt is None else graph_module.Context(system_prompt=system_prompt)
    state = graph_module.State(messages=[HumanMessage(content="hi")])

    await getattr(graph_module, node)(state, SimpleNamespace(context=context))

    return model.messages[0]["content"]


@pytest.mark.parametrize(("graph_path", "node", "prompts_path"), NODES)
async def test_default_prompt_gets_the_system_time(
    monkeypatch: pytest.MonkeyPatch, examples_on_path: None, graph_path: str, node: str, prompts_path: str
) -> None:
    graph_module = importlib.import_module(graph_path)
    prompts = importlib.import_module(prompts_path)

    content = await _system_content(monkeypatch, graph_module, node, None)

    assert content == prompts.SYSTEM_PROMPT.format(system_time=FROZEN_NOW.isoformat())
    assert "{system_time}" not in content


@pytest.mark.parametrize(("graph_path", "node", "prompts_path"), NODES)
@pytest.mark.parametrize(
    "system_prompt",
    ["{0:>999999999}", "{x.__class__}", "{system_time:>999999999}", "{system_time.__class__}", "{}", "{", "}"],
)
async def test_other_braces_in_a_caller_prompt_stay_literal(
    monkeypatch: pytest.MonkeyPatch,
    examples_on_path: None,
    graph_path: str,
    node: str,
    prompts_path: str,
    system_prompt: str,
) -> None:
    graph_module = importlib.import_module(graph_path)

    content = await _system_content(monkeypatch, graph_module, node, system_prompt)

    assert content == system_prompt


@pytest.mark.parametrize(("graph_path", "node", "prompts_path"), NODES)
async def test_caller_prompt_fills_the_placeholder_next_to_literal_braces(
    monkeypatch: pytest.MonkeyPatch, examples_on_path: None, graph_path: str, node: str, prompts_path: str
) -> None:
    graph_module = importlib.import_module(graph_path)

    content = await _system_content(monkeypatch, graph_module, node, "at {system_time} keep {0:>9} and {system_time}")

    assert content == f"at {FROZEN_NOW.isoformat()} keep {{0:>9}} and {FROZEN_NOW.isoformat()}"
