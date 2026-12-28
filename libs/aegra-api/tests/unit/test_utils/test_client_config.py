"""Sanitizing the config and checkpoint a client sends with a run."""

from typing import Any

import pytest
from structlog.testing import capture_logs

from aegra_api.utils.run_utils import (
    SERVER_OWNED_CONFIG_KEYS,
    USER_SHORTHAND_KEYS,
    checkpoint_coordinates,
    sanitize_client_config,
)


def test_root_shorthand_key_moves_into_configurable() -> None:
    assert sanitize_client_config({"model": "gpt"}) == {"configurable": {"model": "gpt"}}


def test_explicit_configurable_value_wins_over_root_shorthand() -> None:
    sanitized = sanitize_client_config({"tenant_id": "victim", "configurable": {"tenant_id": "mine"}})

    assert sanitized["configurable"] == {"tenant_id": "mine"}


@pytest.mark.parametrize("key", sorted(SERVER_OWNED_CONFIG_KEYS))
@pytest.mark.parametrize("placement", ["root", "configurable", "metadata"])
def test_server_owned_key_is_dropped(key: str, placement: str) -> None:
    config: dict[str, Any] = {key: "victim"} if placement == "root" else {placement: {key: "victim"}}

    sanitized = sanitize_client_config(config)

    assert key not in sanitized
    assert key not in sanitized["configurable"]
    assert key not in sanitized.get("metadata", {})


@pytest.mark.parametrize("key", sorted(USER_SHORTHAND_KEYS))
def test_user_shorthand_is_kept_unless_listed_as_server_owned(key: str) -> None:
    config = {"configurable": {key: "chosen"}}

    assert sanitize_client_config(config)["configurable"] == {key: "chosen"}
    owned = SERVER_OWNED_CONFIG_KEYS | USER_SHORTHAND_KEYS
    assert sanitize_client_config(config, server_owned=owned)["configurable"] == {}


def test_dropped_keys_are_logged() -> None:
    with capture_logs() as logs:
        sanitize_client_config({"thread_id": "t", "callbacks": [], "metadata": {"run_id": "r"}})

    assert logs[0]["keys"] == ["callbacks", "metadata.run_id", "thread_id"]
    assert logs[0]["log_level"] == "warning"


def test_nothing_is_logged_for_a_clean_config() -> None:
    with capture_logs() as logs:
        sanitize_client_config({"model": "gpt", "metadata": {"note": "n"}})

    assert logs == []


def test_langgraph_internal_keys_are_dropped() -> None:
    sanitized = sanitize_client_config(
        {"__pregel_runtime": {}, "configurable": {"__pregel_checkpointer": None, "checkpoint_ns": "ns"}}
    )

    assert sanitized["configurable"] == {"checkpoint_ns": "ns"}


def test_client_callbacks_are_dropped() -> None:
    assert sanitize_client_config({"callbacks": [{"handler": "x"}]}) == {"configurable": {}}


def test_langgraph_config_keys_stay_at_the_root() -> None:
    config = {"tags": ["t"], "recursion_limit": 5, "metadata": {"m": 1}, "run_name": "r"}

    sanitized = sanitize_client_config(config)

    assert sanitized == {**config, "configurable": {}}


def test_root_shorthand_with_none_value_is_ignored() -> None:
    assert sanitize_client_config({"model": None}) == {"configurable": {}}


@pytest.mark.parametrize("config", [None, {}, {"configurable": None, "metadata": None}])
def test_empty_config_gives_empty_configurable(config: dict[str, Any] | None) -> None:
    assert sanitize_client_config(config) == {"configurable": {}}


@pytest.mark.parametrize("field", ["configurable", "metadata"])
def test_non_mapping_section_is_rejected(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        sanitize_client_config({field: ["thread_id"]})


def test_input_config_is_not_mutated() -> None:
    config = {"model": "gpt", "configurable": {"nested": {"a": 1}}}

    sanitized = sanitize_client_config(config)
    sanitized["configurable"]["nested"]["a"] = 2

    assert config == {"model": "gpt", "configurable": {"nested": {"a": 1}}}


def test_checkpoint_keeps_only_checkpoint_coordinates() -> None:
    checkpoint = {
        "checkpoint_id": "cp-1",
        "checkpoint_ns": "ns",
        "checkpoint_map": {"": "cp-0"},
        "thread_id": "victim",
        "user_id": "victim",
        "langgraph_auth_user": {"identity": "victim"},
        "tenant_id": "victim",
    }

    assert checkpoint_coordinates(checkpoint) == {
        "checkpoint_id": "cp-1",
        "checkpoint_ns": "ns",
        "checkpoint_map": {"": "cp-0"},
    }


@pytest.mark.parametrize("checkpoint", [None, {}, {"checkpoint_id": None}])
def test_empty_checkpoint_gives_no_coordinates(checkpoint: dict[str, Any] | None) -> None:
    assert checkpoint_coordinates(checkpoint) == {}
