"""Unit tests for HTTP and store configuration loading"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from aegra_api import config as config_module
from aegra_api.config import (
    get_extensions,
    load_checkpointer_config,
    load_http_config,
    load_store_config,
    parse_store_ttl_config,
)
from aegra_api.settings import settings


@pytest.fixture(autouse=True)
def _discover_config_from_cwd(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve the config from the test's working directory, not an `AEGRA_CONFIG` set in the environment."""
    monkeypatch.setattr(settings.app, "AEGRA_CONFIG", None)


@pytest.fixture
def logged_warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Warnings the config module logs; structlog output does not reach caplog."""
    recorded: list[str] = []
    monkeypatch.setattr(config_module.logger, "warning", lambda event, *args, **kwargs: recorded.append(event))
    return recorded


def test_load_http_config_from_aegra_json(tmp_path, monkeypatch):
    """Test loading HTTP config from aegra.json"""
    # Change to temp directory
    monkeypatch.chdir(tmp_path)

    # Create aegra.json with http config
    config_file = tmp_path / "aegra.json"
    config_file.write_text(
        json.dumps(
            {
                "graphs": {"test": "./test.py:graph"},
                "http": {
                    "app": "./custom.py:app",
                    "enable_custom_route_auth": True,
                },
            }
        )
    )

    config = load_http_config()

    assert config is not None
    assert config["app"] == "./custom.py:app"
    assert config["enable_custom_route_auth"] is True


def test_load_http_config_from_langgraph_json(tmp_path, monkeypatch):
    """Test loading HTTP config from langgraph.json fallback"""
    # Change to temp directory
    monkeypatch.chdir(tmp_path)

    # Create langgraph.json with http config (no aegra.json)
    config_file = tmp_path / "langgraph.json"
    config_file.write_text(
        json.dumps(
            {
                "graphs": {"test": "./test.py:graph"},
                "http": {
                    "app": "./custom.py:app",
                },
            }
        )
    )

    config = load_http_config()

    assert config is not None
    assert config["app"] == "./custom.py:app"


def test_load_http_config_prefers_aegra_json(tmp_path, monkeypatch):
    """Test that aegra.json takes precedence over langgraph.json"""
    # Change to temp directory
    monkeypatch.chdir(tmp_path)

    # Create both config files
    aegra_config = tmp_path / "aegra.json"
    aegra_config.write_text(
        json.dumps(
            {
                "graphs": {"test": "./test.py:graph"},
                "http": {"app": "./aegra_custom.py:app"},
            }
        )
    )

    langgraph_config = tmp_path / "langgraph.json"
    langgraph_config.write_text(
        json.dumps(
            {
                "graphs": {"test": "./test.py:graph"},
                "http": {"app": "./langgraph_custom.py:app"},
            }
        )
    )

    config = load_http_config()

    assert config is not None
    assert config["app"] == "./aegra_custom.py:app"


def test_load_http_config_no_config(tmp_path, monkeypatch):
    """Test loading when no config file exists"""
    # Change to temp directory
    monkeypatch.chdir(tmp_path)

    config = load_http_config()

    assert config is None


def test_load_http_config_no_http_section(tmp_path, monkeypatch):
    """Test loading when config exists but no http section"""
    # Change to temp directory
    monkeypatch.chdir(tmp_path)

    config_file = tmp_path / "aegra.json"
    config_file.write_text(json.dumps({"graphs": {"test": "./test.py:graph"}}))

    config = load_http_config()

    assert config is None


def test_load_http_config_invalid_json(tmp_path, monkeypatch):
    """Test loading when config file has invalid JSON"""
    # Change to temp directory
    monkeypatch.chdir(tmp_path)

    config_file = tmp_path / "aegra.json"
    config_file.write_text("{ invalid json }")

    # Should return None and log warning
    config = load_http_config()

    assert config is None


# ============================================================================
# Store Config Tests
# ============================================================================


def test_load_store_config_with_index(tmp_path, monkeypatch):
    """Test loading store config with index configuration"""
    monkeypatch.chdir(tmp_path)

    config_file = tmp_path / "aegra.json"
    config_file.write_text(
        json.dumps(
            {
                "graphs": {"test": "./test.py:graph"},
                "store": {
                    "index": {
                        "dims": 1536,
                        "embed": "openai:text-embedding-3-small",
                    }
                },
            }
        )
    )

    config = load_store_config()

    assert config is not None
    assert config["index"]["dims"] == 1536
    assert config["index"]["embed"] == "openai:text-embedding-3-small"


def test_load_store_config_with_ttl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """store.ttl is read from aegra.json alongside the other store keys"""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "aegra.json").write_text(json.dumps({"store": {"ttl": {"default_ttl": 90, "refresh_on_read": False}}}))

    config = load_store_config()

    assert config is not None
    assert config["ttl"] == {"default_ttl": 90, "refresh_on_read": False}


def test_parse_store_ttl_config_absent_means_disabled() -> None:
    assert parse_store_ttl_config(None) is None


def test_parse_store_ttl_config_applies_defaults() -> None:
    """An empty block enables per-item TTLs and the sweeper without a default expiry"""
    assert parse_store_ttl_config({}) == {"refresh_on_read": True}


def test_parse_store_ttl_config_passes_values_through() -> None:
    config = parse_store_ttl_config({"refresh_on_read": False, "default_ttl": 1440, "sweep_interval_minutes": 10})

    assert config == {"refresh_on_read": False, "default_ttl": 1440.0, "sweep_interval_minutes": 10.0}


@pytest.mark.parametrize(
    "raw",
    [
        "60",
        [60],
        {"default_ttl": 0},
        {"default_ttl": -1},
        {"default_ttl": "60"},
        {"default_ttl": True},
        {"default_ttl": 10**12},
        {"default_ttl": 0.5},
        {"sweep_interval_minutes": 0},
        {"refresh_on_read": "yes"},
        {"default_ttls": 60},
    ],
)
def test_parse_store_ttl_config_rejects_invalid_blocks(raw: object) -> None:
    """A broken retention policy must fail loudly instead of being ignored"""
    with pytest.raises(ValueError, match="store.ttl"):
        parse_store_ttl_config(raw)


def test_load_store_config_no_config(tmp_path, monkeypatch):
    """Test loading when no config file exists"""
    monkeypatch.chdir(tmp_path)

    config = load_store_config()

    assert config is None


def test_load_store_config_no_store_section(tmp_path, monkeypatch):
    """Test loading when config exists but no store section"""
    monkeypatch.chdir(tmp_path)

    config_file = tmp_path / "aegra.json"
    config_file.write_text(json.dumps({"graphs": {"test": "./test.py:graph"}}))

    config = load_store_config()

    assert config is None


def test_load_store_config_from_langgraph_json(tmp_path, monkeypatch):
    """Test loading store config from langgraph.json fallback"""
    monkeypatch.chdir(tmp_path)

    config_file = tmp_path / "langgraph.json"
    config_file.write_text(
        json.dumps(
            {
                "graphs": {"test": "./test.py:graph"},
                "store": {
                    "index": {
                        "dims": 768,
                        "embed": "cohere:embed-english-v3.0",
                    }
                },
            }
        )
    )

    config = load_store_config()

    assert config is not None
    assert config["index"]["dims"] == 768
    assert config["index"]["embed"] == "cohere:embed-english-v3.0"


# ============================================================================
# Checkpointer Config Tests
# ============================================================================


def test_load_checkpointer_config_with_ttl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test loading checkpointer config with a ttl block"""
    monkeypatch.chdir(tmp_path)

    config_file = tmp_path / "aegra.json"
    config_file.write_text(
        json.dumps(
            {
                "graphs": {"test": "./test.py:graph"},
                "checkpointer": {"ttl": {"strategy": "delete", "default_ttl": 43200}},
            }
        )
    )

    config = load_checkpointer_config()

    assert config is not None
    assert config["ttl"]["strategy"] == "delete"
    assert config["ttl"]["default_ttl"] == 43200


def test_load_checkpointer_config_no_section(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test loading when config exists but has no checkpointer section"""
    monkeypatch.chdir(tmp_path)

    config_file = tmp_path / "aegra.json"
    config_file.write_text(json.dumps({"graphs": {"test": "./test.py:graph"}}))

    config = load_checkpointer_config()

    assert config is None


def test_load_checkpointer_config_no_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test loading when no config file exists"""
    monkeypatch.chdir(tmp_path)

    config = load_checkpointer_config()

    assert config is None


def test_get_extensions_returns_section_from_aegra_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "aegra.json").write_text(
        json.dumps(
            {
                "graphs": {"agent": "./graph.py:graph"},
                "extensions": {"my_app": {"default_graph_id": "agent"}},
            }
        )
    )

    extensions = get_extensions()

    assert extensions == {"my_app": {"default_graph_id": "agent"}}


def test_get_extensions_reads_langgraph_json_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "langgraph.json").write_text(json.dumps({"extensions": {"my_app": {"flag": True}}}))

    extensions = get_extensions()

    assert extensions == {"my_app": {"flag": True}}


def test_get_extensions_reads_file_resolved_by_aegra_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "aegra.json").write_text(json.dumps({"extensions": {"source": "aegra.json"}}))
    custom = tmp_path / "production.json"
    custom.write_text(json.dumps({"extensions": {"source": "production.json"}}))

    with patch.object(settings.app, "AEGRA_CONFIG", str(custom)):
        extensions = get_extensions()

    assert extensions == {"source": "production.json"}


def test_get_extensions_prefers_aegra_json_over_langgraph_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "aegra.json").write_text(json.dumps({"extensions": {"source": "aegra.json"}}))
    (tmp_path / "langgraph.json").write_text(json.dumps({"extensions": {"source": "langgraph.json"}}))

    extensions = get_extensions()

    assert extensions == {"source": "aegra.json"}


def test_get_extensions_returns_empty_dict_when_no_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    assert get_extensions() == {}


def test_get_extensions_returns_empty_dict_when_section_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, logged_warnings: list[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "aegra.json").write_text(json.dumps({"graphs": {"agent": "./graph.py:graph"}}))

    extensions = get_extensions()

    assert extensions == {}
    assert logged_warnings == []


@pytest.mark.parametrize("value", [None, ["a", "b"], "my_app", 42, True])
def test_get_extensions_warns_and_returns_empty_dict_when_section_not_an_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, logged_warnings: list[str], value: object
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "aegra.json").write_text(json.dumps({"extensions": value}))

    extensions = get_extensions()

    assert extensions == {}
    assert len(logged_warnings) == 1
    assert "not a JSON object" in logged_warnings[0]


def test_get_extensions_returns_empty_dict_when_config_invalid_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "aegra.json").write_text("{not json")

    assert get_extensions() == {}


def test_get_extensions_does_not_interpret_contents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    contents = {"auth": {"unknown": 1}, "graphs": None, "nested": {"list": [1, {"x": None}]}}
    (tmp_path / "aegra.json").write_text(json.dumps({"extensions": contents}))

    assert get_extensions() == contents
