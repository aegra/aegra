"""Both templates fill `{system_time}` in a caller-set prompt and leave other braces literal."""

import importlib
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, tzinfo
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

from aegra_cli.cli import cli
from aegra_cli.templates import slugify

# The rendered graphs import langchain, which is only in aegra-api's dev group
pytest.importorskip("langchain")
lc_messages = pytest.importorskip("langchain_core.messages")

FROZEN_NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)

# (template number for `aegra init -t`, node function in the rendered graph)
TEMPLATES = [("1", "chatbot"), ("2", "call_model")]


class FrozenDatetime:
    @staticmethod
    def now(tz: tzinfo | None = None) -> datetime:
        return FROZEN_NOW.astimezone(tz)


class RecordingModel:
    def __init__(self) -> None:
        self.messages: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> "RecordingModel":
        return self

    async def ainvoke(self, messages: list[Any]) -> Any:
        self.messages = messages
        return lc_messages.AIMessage(content="ok")


@pytest.fixture(params=TEMPLATES, ids=["simple-chatbot", "react-agent"])
def rendered_project(
    request: pytest.FixtureRequest,
    cli_runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[str, str]]:
    template, node = request.param
    project_dir = tmp_path / f"prompt-t{template}"
    result = cli_runner.invoke(cli, ["init", str(project_dir), "-t", template])
    assert result.exit_code == 0
    slug = slugify(f"prompt-t{template}")
    monkeypatch.syspath_prepend(str(project_dir / "src"))
    monkeypatch.delenv("SYSTEM_PROMPT", raising=False)
    yield slug, node
    for name in [name for name in sys.modules if name.split(".")[0] == slug]:
        del sys.modules[name]


async def _system_content(
    monkeypatch: pytest.MonkeyPatch, rendered_project: tuple[str, str], system_prompt: str | None
) -> str:
    slug, node = rendered_project
    graph_module: ModuleType = importlib.import_module(f"{slug}.graph")
    context_module = importlib.import_module(f"{slug}.context")
    state_module = importlib.import_module(f"{slug}.state")
    model = RecordingModel()

    def load_chat_model(fully_specified_name: str) -> RecordingModel:
        return model

    monkeypatch.setattr(graph_module, "load_chat_model", load_chat_model)
    monkeypatch.setattr(graph_module, "datetime", FrozenDatetime)
    context = (
        context_module.Context()
        if system_prompt is None
        else context_module.Context(system_prompt=system_prompt)
    )
    state = state_module.State(messages=[lc_messages.HumanMessage(content="hi")])

    await getattr(graph_module, node)(state, SimpleNamespace(context=context))

    return model.messages[0].content


@pytest.mark.asyncio
async def test_default_prompt_gets_the_system_time(
    monkeypatch: pytest.MonkeyPatch, rendered_project: tuple[str, str]
) -> None:
    prompts = importlib.import_module(f"{rendered_project[0]}.prompts")

    content = await _system_content(monkeypatch, rendered_project, None)

    assert content == prompts.SYSTEM_PROMPT.format(system_time=FROZEN_NOW.isoformat())
    assert "{system_time}" not in content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "system_prompt",
    [
        "{0:>999999999}",
        "{x.__class__}",
        "{system_time:>999999999}",
        "{system_time.__class__}",
        "{}",
        "{",
        "}",
    ],
)
async def test_other_braces_in_a_caller_prompt_stay_literal(
    monkeypatch: pytest.MonkeyPatch, rendered_project: tuple[str, str], system_prompt: str
) -> None:
    content = await _system_content(monkeypatch, rendered_project, system_prompt)

    assert content == system_prompt


@pytest.mark.asyncio
async def test_caller_prompt_fills_the_placeholder_next_to_literal_braces(
    monkeypatch: pytest.MonkeyPatch, rendered_project: tuple[str, str]
) -> None:
    content = await _system_content(
        monkeypatch, rendered_project, "at {system_time} keep {0:>9} and {system_time}"
    )

    assert content == f"at {FROZEN_NOW.isoformat()} keep {{0:>9}} and {FROZEN_NOW.isoformat()}"
