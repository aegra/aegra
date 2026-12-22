"""Aegra graph factory integrating Battle Training's keyless Streamable HTTP MCP.

Demonstrates how to connect an Aegra graph factory (``@asynccontextmanager`` with
``ServerRuntime[BattleTrainingContext]``) to a remote, keyless, read-only
Streamable HTTP MCP server (``https://api.battle.training/mcp``) without
requiring any API keys or local subprocesses.

Usage in ``aegra.json``::

    {
      "graphs": {
        "battle_training_mcp": "./examples/battle_training_mcp/graph.py:graph"
      }
    }
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, cast
from urllib.parse import urlparse

try:
    from .mcp_client import DEFAULT_MCP_URL, BattleTrainingMCPClient, MCPToolSpec
except ImportError:
    _client_path = Path(__file__).with_name("mcp_client.py")
    _client_spec = importlib.util.spec_from_file_location("battle_training_mcp_client", _client_path)
    if _client_spec is None or _client_spec.loader is None:
        raise ImportError(f"Unable to load sibling mcp_client module from {_client_path}") from None
    _client_mod = importlib.util.module_from_spec(_client_spec)
    sys.modules[_client_spec.name] = _client_mod
    _client_spec.loader.exec_module(_client_mod)
    DEFAULT_MCP_URL = _client_mod.DEFAULT_MCP_URL
    BattleTrainingMCPClient = _client_mod.BattleTrainingMCPClient
    MCPToolSpec = _client_mod.MCPToolSpec

ALLOWED_MCP_HOSTS: frozenset[str] = frozenset({"api.battle.training"})

try:
    from langchain.chat_models import init_chat_model
    from langchain_core.messages import AIMessage, AnyMessage, SystemMessage
    from langchain_core.tools import BaseTool, StructuredTool
    from langgraph.graph import StateGraph, add_messages
    from langgraph.prebuilt import ToolNode
    from langgraph.runtime import Runtime
    from langgraph_sdk.runtime import ServerRuntime
    from typing_extensions import TypedDict

    _HAS_LANGGRAPH = True
except ImportError:  # pragma: no cover - allows standalone client/unit testing
    _HAS_LANGGRAPH = False
    init_chat_model = None  # type: ignore[assignment]
    AIMessage = Any  # type: ignore[assignment,misc]
    AnyMessage = Any  # type: ignore[assignment,misc]
    SystemMessage = Any  # type: ignore[assignment,misc]
    BaseTool = Any  # type: ignore[assignment,misc]
    StructuredTool = Any  # type: ignore[assignment,misc]
    Runtime = Any  # type: ignore[assignment,misc]
    ServerRuntime = Any  # type: ignore[assignment,misc]
    TypedDict = dict  # type: ignore[assignment,misc]

    def add_messages(left: list[Any], right: list[Any]) -> list[Any]:
        return [*left, *right]


@dataclass
class BattleTrainingContext:
    """Typed runtime context for the Battle Training MCP graph."""

    mcp_url: str = DEFAULT_MCP_URL
    model: str = "openai/gpt-4o-mini"
    system_prompt: str = (
        "You are a competitive programming assistant connected to Battle Training "
        "via read-only Streamable HTTP MCP tools. Use the available tools to inspect "
        "the ladder, challenges, and match statistics."
    )
    enable_mcp: bool = True
    ladder_limit: int = 10


if _HAS_LANGGRAPH:

    class State(TypedDict):
        """Minimal chat state for the Battle Training MCP agent."""

        messages: Annotated[list[AnyMessage], add_messages]

else:
    State = dict[str, Any]  # type: ignore[assignment,misc]


def _validate_mcp_url(url: str) -> str:
    """Restrict ``mcp_url`` to allowlisted HTTPS Battle Training endpoints (SSRF guard)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in ALLOWED_MCP_HOSTS:
        raise ValueError(
            f"Unsupported mcp_url {url!r}: only HTTPS endpoints on "
            f"{', '.join(sorted(ALLOWED_MCP_HOSTS))} are permitted."
        )
    return url


def build_mcp_langchain_tools(
    client: BattleTrainingMCPClient,
    specs: list[MCPToolSpec],
) -> list[BaseTool]:
    """Wrap discovered Battle Training MCP tools as LangChain ``StructuredTool``s."""
    if not _HAS_LANGGRAPH:
        return []

    wrapped: list[BaseTool] = []
    for spec in specs:
        tool_name = spec.name
        schema = spec.input_schema if isinstance(spec.input_schema, dict) and spec.input_schema else {
            "type": "object",
            "properties": {},
        }

        async def _invoke(_tool_name: str = tool_name, **kwargs: Any) -> str:
            result = await client.call_tool(_tool_name, kwargs)
            return json.dumps(result, ensure_ascii=False)

        wrapped.append(
            StructuredTool.from_function(
                coroutine=_invoke,
                name=spec.name,
                description=spec.description or f"Call Battle Training MCP tool '{spec.name}'.",
                args_schema=schema,
            )
        )
    return wrapped


def _load_chat_model(fully_specified_name: str) -> Any:
    """Load a chat model using ``provider/model`` format (matching ``examples/factory``)."""
    if init_chat_model is None:
        raise RuntimeError("langchain is required to load chat models. Install project dependencies with: uv sync")
    provider, model = fully_specified_name.split("/", maxsplit=1)
    return init_chat_model(model, model_provider=provider)


def _build_graph(tools: list[BaseTool]) -> Any:
    """Compile the LangGraph ``StateGraph`` with optional MCP ``ToolNode``."""
    if not _HAS_LANGGRAPH:
        raise RuntimeError(
            "langgraph and langchain-core are required to compile the graph. Install project dependencies with: uv sync"
        )

    async def call_model(state: State, runtime: Runtime[BattleTrainingContext]) -> dict[str, list[AIMessage]]:
        ctx = runtime.context
        model = _load_chat_model(ctx.model)
        if tools:
            model = model.bind_tools(tools)

        existing = list(state.get("messages", []))
        system_msg = ctx.system_prompt
        if existing and isinstance(existing[0], SystemMessage) and existing[0].content == system_msg:
            messages = existing
        else:
            messages = [SystemMessage(content=system_msg), *existing]

        response = cast("AIMessage", await model.ainvoke(messages))
        return {"messages": [response]}

    def route_output(state: State) -> Literal["__end__", "tools"]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "__end__"

    builder = StateGraph(State, context_schema=BattleTrainingContext)
    builder.add_node("call_model", call_model)
    builder.add_edge("__start__", "call_model")

    if tools:
        builder.add_node("tools", ToolNode(tools))
        builder.add_conditional_edges("call_model", route_output)
        builder.add_edge("tools", "call_model")
    else:
        builder.add_edge("call_model", "__end__")

    return builder.compile(name="Battle Training MCP Agent")


def _resolve_context(runtime: ServerRuntime[BattleTrainingContext] | None) -> BattleTrainingContext:
    """Extract ``BattleTrainingContext`` from Aegra's ``ServerRuntime``."""
    ert = getattr(runtime, "execution_runtime", None)
    if ert is not None:
        raw = getattr(ert, "context", None)
        if isinstance(raw, BattleTrainingContext):
            return raw
        if isinstance(raw, dict):
            return BattleTrainingContext(**raw)
    return BattleTrainingContext()


@asynccontextmanager
async def graph(
    config: dict[str, Any],
    runtime: ServerRuntime[BattleTrainingContext],
) -> AsyncIterator[Any]:
    """Aegra 2-param async factory that manages the Battle Training MCP session."""
    del config
    ctx = _resolve_context(runtime)
    ert = getattr(runtime, "execution_runtime", None)

    tools: list[BaseTool] = []
    client: BattleTrainingMCPClient | None = None

    if ctx.enable_mcp and ert is not None:
        safe_url = _validate_mcp_url(ctx.mcp_url)
        client = BattleTrainingMCPClient(url=safe_url)
        await client.__aenter__()
        specs = await client.list_tools()
        tools = build_mcp_langchain_tools(client, specs)

    compiled = _build_graph(tools)
    try:
        yield compiled
    finally:
        if client is not None:
            await client.__aexit__(None, None, None)
