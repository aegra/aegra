"""The LangGraph config the server builds for runs and thread reads."""

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any, TypedDict
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from aegra_api.models.auth import User
from aegra_api.models.run_job import CronTrigger
from aegra_api.services.langgraph_service import create_run_config, create_thread_config, inject_user_context

USER = User(identity="user-123", display_name="Test User", permissions=["threads:read"])
TRIGGER = CronTrigger(cron_id="cron-1", scheduled_time=datetime(2026, 1, 1, 9, 0, tzinfo=UTC))
CRON_VALUES = {"cron_id": "cron-1", "cron_scheduled_time": "2026-01-01T09:00:00+00:00"}
SERVER_VALUES = {
    "thread_id": "thread-456",
    "run_id": "run-789",
    "assistant_id": "asst-1",
    "graph_id": "agent",
    "langgraph_auth_user_id": "user-123",
    "langgraph_auth_permissions": ["threads:read"],
}
USER_SHORTHAND_VALUES = {"user_id": "user-123", "user_display_name": "Test User"}


@pytest.fixture(autouse=True)
def _no_tracing() -> Iterator[None]:
    with patch("aegra_api.services.langgraph_service.get_tracing_callbacks", return_value=[]):
        yield


@pytest.fixture(autouse=True)
def _auth_module_configured() -> Iterator[None]:
    with patch("aegra_api.services.langgraph_service.auth_module_configured", return_value=True):
        yield


@pytest.fixture
def no_auth_module() -> Iterator[None]:
    with patch("aegra_api.services.langgraph_service.auth_module_configured", return_value=False):
        yield


def _run_config(
    user: User | None = USER,
    *,
    additional_config: dict[str, Any] | None = None,
    checkpoint: dict[str, Any] | None = None,
    trigger: CronTrigger | None = None,
) -> dict[str, Any]:
    return create_run_config(
        "run-789",
        "thread-456",
        user,
        assistant_id="asst-1",
        graph_id="agent",
        additional_config=additional_config,
        checkpoint=checkpoint,
        trigger=trigger,
    )


def _spoofed_config(key: str, source: str) -> dict[str, Any]:
    spoof: dict[str, Any] = {key: "victim"}
    if source == "checkpoint":
        return _run_config(checkpoint=spoof)
    if source == "metadata":
        return _run_config(additional_config={"metadata": spoof})
    return _run_config(additional_config=spoof if source == "root" else {"configurable": spoof})


def test_inject_user_context_sets_every_identity_key() -> None:
    configurable = inject_user_context(USER, {})["configurable"]

    assert configurable["user_id"] == "user-123"
    assert configurable["user_display_name"] == "Test User"
    assert configurable["langgraph_auth_user"] is USER
    assert configurable["langgraph_auth_user_id"] == "user-123"
    assert configurable["langgraph_auth_permissions"] == ["threads:read"]


def test_inject_user_context_falls_back_to_identity_for_display_name() -> None:
    configurable = inject_user_context(User(identity="u"), {})["configurable"]

    assert configurable["user_display_name"] == "u"
    assert configurable["langgraph_auth_permissions"] == []


def test_inject_user_context_replaces_auth_keys_and_keeps_existing_shorthand() -> None:
    existing = {
        "user_id": "chosen",
        "langgraph_auth_user": {"identity": "victim"},
        "langgraph_auth_user_id": "victim",
        "langgraph_auth_permissions": ["admin"],
        "team": "t1",
    }

    configurable = inject_user_context(USER, {"configurable": existing})["configurable"]

    assert configurable["langgraph_auth_user"] is USER
    assert configurable["langgraph_auth_user_id"] == "user-123"
    assert configurable["langgraph_auth_permissions"] == ["threads:read"]
    assert configurable["user_id"] == "chosen"
    assert configurable["team"] == "t1"


def test_inject_user_context_without_user_drops_auth_keys() -> None:
    config = inject_user_context(None, {"configurable": {"langgraph_auth_user_id": "victim", "team": "t1"}})

    assert config == {"configurable": {"team": "t1"}}


def test_thread_config_pins_thread_and_user() -> None:
    configurable = create_thread_config("thread-456", USER)["configurable"]

    assert configurable["thread_id"] == "thread-456"
    assert configurable["user_id"] == "user-123"
    assert configurable["langgraph_auth_user"] is USER


def test_run_config_sets_server_values() -> None:
    config = _run_config()

    expected = {**SERVER_VALUES, **USER_SHORTHAND_VALUES}
    assert {k: config["configurable"][k] for k in expected} == expected
    assert config["configurable"]["langgraph_auth_user"] is USER
    assert config["run_id"] == "run-789"


@pytest.mark.parametrize("key", sorted({**SERVER_VALUES, **USER_SHORTHAND_VALUES}))
@pytest.mark.parametrize("source", ["root", "configurable", "checkpoint"])
def test_run_config_ignores_client_value_for_server_key(key: str, source: str) -> None:
    config = _spoofed_config(key, source)

    assert config["configurable"][key] == {**SERVER_VALUES, **USER_SHORTHAND_VALUES}[key]


@pytest.mark.parametrize("key", sorted({**SERVER_VALUES, **USER_SHORTHAND_VALUES}))
def test_run_config_drops_client_metadata_for_server_key(key: str) -> None:
    assert key not in _spoofed_config(key, "metadata")["metadata"]


@pytest.mark.usefixtures("no_auth_module")
@pytest.mark.parametrize("source", ["root", "configurable"])
def test_without_auth_module_client_may_name_its_user(source: str) -> None:
    config = _spoofed_config("user_id", source)

    assert config["configurable"]["user_id"] == "victim"
    assert config["configurable"]["langgraph_auth_user_id"] == "user-123"


@pytest.mark.usefixtures("no_auth_module")
@pytest.mark.parametrize("key", sorted(SERVER_VALUES))
def test_without_auth_module_server_keys_are_still_pinned(key: str) -> None:
    assert _spoofed_config(key, "configurable")["configurable"][key] == SERVER_VALUES[key]


def test_run_config_ignores_client_langgraph_auth_user() -> None:
    config = _run_config(additional_config={"langgraph_auth_user": {"identity": "victim"}})

    assert config["configurable"]["langgraph_auth_user"] is USER


def test_run_config_ignores_client_root_run_id() -> None:
    assert _run_config(additional_config={"run_id": "victim-run"})["run_id"] == "run-789"


def test_run_config_without_user_has_no_auth_keys() -> None:
    config = _run_config(None, additional_config={"configurable": {"langgraph_auth_user_id": "victim"}})

    assert "langgraph_auth_user_id" not in config["configurable"]
    assert "langgraph_auth_user" not in config["configurable"]


def test_run_config_moves_root_shorthand_into_configurable() -> None:
    config = _run_config(additional_config={"model": "gpt", "recursion_limit": 5})

    assert config["configurable"]["model"] == "gpt"
    assert "model" not in config
    assert config["recursion_limit"] == 5


def test_run_config_keeps_handler_value_over_root_shorthand() -> None:
    config = _run_config(additional_config={"tenant_id": "victim", "configurable": {"tenant_id": "handler-set"}})

    assert config["configurable"]["tenant_id"] == "handler-set"


def test_run_config_checkpoint_applies_only_checkpoint_keys() -> None:
    config = _run_config(
        additional_config={"configurable": {"tenant_id": "handler-set"}},
        checkpoint={"checkpoint_id": "cp-1", "checkpoint_ns": "ns", "tenant_id": "victim"},
    )

    assert config["configurable"]["checkpoint_id"] == "cp-1"
    assert config["configurable"]["checkpoint_ns"] == "ns"
    assert config["configurable"]["tenant_id"] == "handler-set"


def test_run_config_drops_langgraph_internal_keys() -> None:
    config = _run_config(additional_config={"configurable": {"__pregel_checkpointer": None}})

    assert "__pregel_checkpointer" not in config["configurable"]


def test_run_config_uses_only_server_tracing_callbacks() -> None:
    tracing_callback = Mock()

    with patch("aegra_api.services.langgraph_service.get_tracing_callbacks", return_value=[tracing_callback]):
        config = _run_config(additional_config={"callbacks": [{"client": "callback"}]})

    assert config["callbacks"] == [tracing_callback]


def test_run_config_drops_client_callbacks_without_tracing() -> None:
    assert "callbacks" not in _run_config(additional_config={"callbacks": [{"client": "callback"}]})


def test_run_config_server_tracing_metadata_wins() -> None:
    with patch(
        "aegra_api.services.langgraph_service.get_tracing_metadata",
        return_value={"langfuse_user_id": "user-123"},
    ):
        config = _run_config(additional_config={"metadata": {"langfuse_user_id": "victim", "note": "n"}})

    assert config["metadata"] == {"langfuse_user_id": "user-123", "note": "n"}


def test_run_config_pins_cron_keys_from_the_trigger() -> None:
    configurable = _run_config(trigger=TRIGGER)["configurable"]

    assert {k: configurable[k] for k in CRON_VALUES} == CRON_VALUES


@pytest.mark.parametrize("key", sorted(CRON_VALUES))
@pytest.mark.parametrize("source", ["root", "configurable", "checkpoint", "metadata"])
def test_request_run_carries_no_client_cron_key(key: str, source: str) -> None:
    config = _spoofed_config(key, source)

    assert key not in config["configurable"]
    assert key not in config["metadata"]


@pytest.mark.parametrize("key", sorted(CRON_VALUES))
@pytest.mark.parametrize("source", ["root", "configurable", "checkpoint"])
def test_client_cron_key_cannot_override_the_trigger(key: str, source: str) -> None:
    spoof: dict[str, Any] = {key: "victim"}
    if source == "checkpoint":
        config = _run_config(checkpoint=spoof, trigger=TRIGGER)
    else:
        config = _run_config(additional_config=spoof if source == "root" else {"configurable": spoof}, trigger=TRIGGER)

    assert config["configurable"][key] == CRON_VALUES[key]


class _State(TypedDict, total=False):
    seen: dict[str, Any]
    count: int


def _record(state: _State, config: RunnableConfig) -> _State:
    configurable = config["configurable"]
    auth_user = configurable.get("langgraph_auth_user")
    return {
        "seen": {
            "thread_id": configurable["thread_id"],
            "user_id": configurable.get("user_id"),
            "auth_identity": getattr(auth_user, "identity", None),
            "metadata_thread_id": config["metadata"].get("thread_id"),
        },
        "count": state.get("count", 0) + 1,
    }


async def test_graph_runs_on_the_pinned_thread_and_identity_despite_client_keys() -> None:
    """LangGraph copies root config keys over `configurable` at graph start, so test a real graph."""
    graph = StateGraph(_State).add_node("record", _record).add_edge(START, "record").add_edge("record", END)
    compiled = graph.compile(checkpointer=InMemorySaver())
    await compiled.ainvoke({"count": 100}, {"configurable": {"thread_id": "victim-thread"}})

    attack = {
        "thread_id": "victim-thread",
        "user_id": "victim",
        "langgraph_auth_user": {"identity": "victim"},
        "metadata": {"thread_id": "victim-thread"},
    }
    config = create_run_config(
        str(uuid4()), "thread-456", USER, assistant_id="a", graph_id="g", additional_config=attack
    )
    out = await compiled.ainvoke({}, config)

    assert out["seen"] == {
        "thread_id": "thread-456",
        "user_id": "user-123",
        "auth_identity": "user-123",
        "metadata_thread_id": "thread-456",
    }
    assert out["count"] == 1
    victim_state = await compiled.aget_state({"configurable": {"thread_id": "victim-thread"}})
    assert victim_state.values["count"] == 101


def _record_cron_keys(state: _State, config: RunnableConfig) -> _State:
    return {"seen": {key: config["configurable"].get(key) for key in CRON_VALUES}}


@pytest.mark.parametrize("trigger", [None, TRIGGER])
def test_graph_sees_only_the_triggers_cron_keys(trigger: CronTrigger | None) -> None:
    """LangGraph copies root config keys over `configurable`, so forged root cron keys need a real graph."""
    graph = StateGraph(_State).add_node("record", _record_cron_keys).add_edge(START, "record").add_edge("record", END)
    forged = {"cron_id": "forged", "cron_scheduled_time": "1999-01-01T00:00:00+00:00"}

    out = graph.compile().invoke({}, _run_config(additional_config=forged, trigger=trigger))

    assert out["seen"] == (CRON_VALUES if trigger else dict.fromkeys(CRON_VALUES))
