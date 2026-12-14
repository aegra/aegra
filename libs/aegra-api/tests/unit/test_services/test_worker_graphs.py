"""The production path must fail before executing an unprotected graph."""

import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Self

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.pregel import Pregel
from psycopg import AsyncConnection
from psycopg.rows import DictRow
from psycopg_pool import AsyncConnectionPool

from aegra_api.core.active_runs import RunAttempt
from aegra_api.core.database import db_manager
from aegra_api.models.auth import User
from aegra_api.services.graph_factory import classify_factory, clear_factory_registry
from aegra_api.services.langgraph_service import LangGraphService


@dataclass
class State:
    value: str


@pytest.fixture(params=["static", "factory"])
def service(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[LangGraphService]:
    instance = LangGraphService()
    instance._graph_registry["test"] = {"file_path": "test.py", "export_name": "graph"}
    pool = AsyncConnectionPool[AsyncConnection[DictRow]](open=False)
    monkeypatch.setattr(db_manager, "get_checkpointer", lambda: AsyncPostgresSaver(pool))
    monkeypatch.setattr(db_manager, "get_store", lambda: None)
    if request.param == "factory":

        def factory(config: dict[str, Any]) -> Pregel:
            return instance._base_graph_cache["test"]

        classify_factory(factory, "test")
        instance._graph_factories["test"] = factory
    try:
        yield instance
    finally:
        clear_factory_registry("test")


@pytest.mark.parametrize("hook", ["_defaults", "_resolve_checkpointer", "_apply_checkpointer_allowlist"])
async def test_worker_rejects_unsupported_langgraph_when_checkpointer_hook_is_missing(
    service: LangGraphService, monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    builder = StateGraph(State)
    builder.add_node("noop", lambda state: state)
    builder.add_edge(START, "noop")
    service._base_graph_cache["test"] = builder.compile()
    monkeypatch.delattr(Pregel, hook)

    with pytest.raises(RuntimeError, match=rf"Unsupported LangGraph version.*Pregel\.{hook}"):
        async with service.get_graph("test", user=User(identity="owner"), attempt=RunAttempt("run", "worker")):
            pytest.fail("Worker received a graph without a verified checkpointer")


@pytest.mark.parametrize(
    "problem",
    ["copy_failure", "ignored_update", "bound_saver", "root_override", "custom_resolver", "instance_resolver"],
)
async def test_unsafe_worker_graph_never_runs_a_node(
    service: LangGraphService, problem: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[State] = []

    def node(state: State) -> State:
        calls.append(state)
        return state

    builder = StateGraph(State)
    builder.add_node("node", node)
    builder.add_edge(START, "node")
    graph = builder.compile()
    if problem == "copy_failure":

        def unsupported(*, update: dict[str, Any]) -> Pregel:
            raise TypeError("Cannot copy")

        monkeypatch.setattr(graph, "copy", unsupported)
    elif problem == "ignored_update":
        monkeypatch.setattr(graph, "copy", lambda update: graph)
    elif problem == "bound_saver":
        graph = graph.with_config(configurable={"__pregel_checkpointer": InMemorySaver()})
    elif problem == "root_override":
        graph = graph.with_config(__pregel_checkpointer=InMemorySaver())
    elif problem == "instance_resolver":

        class CustomCopy(CompiledStateGraph):
            def copy(self, update: dict[str, Any] | None = None) -> Self:
                copied = super().copy(update)
                monkeypatch.setattr(copied, "_resolve_checkpointer", lambda config: InMemorySaver())
                return copied

        graph = CustomCopy(**vars(graph))
    else:

        class CustomGraph(CompiledStateGraph):
            def _resolve_checkpointer(self, config: RunnableConfig) -> InMemorySaver:
                return InMemorySaver()

        graph = CustomGraph(**vars(graph))

    service._base_graph_cache["test"] = graph
    config = {"configurable": {"thread_id": "thread"}}
    with pytest.raises(RuntimeError, match="worker checkpointer"):
        async with service.get_graph(
            "test", user=User(identity="owner"), config=config, attempt=RunAttempt("run", "worker")
        ) as loaded:
            await loaded.ainvoke({"value": "input"}, config=RunnableConfig(configurable=config["configurable"]))
    assert calls == []
    assert graph.checkpointer is None


async def test_worker_graph_keeps_dependencies_deepcopy_cannot_copy(service: LangGraphService) -> None:
    lock = threading.Lock()
    builder = StateGraph(State)
    builder.add_node("noop", lambda state: state)
    builder.add_edge(START, "noop")
    service._base_graph_cache["test"] = builder.compile().with_config(
        metadata={"team": "a"}, configurable={"client_lock": lock}
    )

    async with service.get_graph("test", user=User(identity="owner"), attempt=RunAttempt("run", "worker")) as graph:
        assert graph.config is not None
        assert graph.config["configurable"]["client_lock"] is lock
        graph.config["metadata"]["run_id"] = "run"

    assert service._base_graph_cache["test"].config["metadata"] == {"team": "a"}
