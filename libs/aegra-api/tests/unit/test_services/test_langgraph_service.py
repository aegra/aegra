"""Unit tests for LangGraphService"""

import json
import sys
import threading
from pathlib import Path
from typing import Any
from unittest.mock import Mock, mock_open, patch

import pytest
from langchain_core.callbacks import BaseCallbackHandler, CallbackManager
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.pregel import Pregel

# Import the settings singleton directly to patch it
from aegra_api import config as config_module
from aegra_api.core import database as dbmod
from aegra_api.services.langgraph_service import (
    LangGraphService,
    _copy_graph_config,
)
from aegra_api.settings import settings


class TestLangGraphServiceInit:
    """Test LangGraphService initialization"""

    def test_init_default_config_path(self):
        """Test initialization with default config path"""
        # Ensure AEGRA_CONFIG is None so it defaults to aegra.json
        with patch.object(settings.app, "AEGRA_CONFIG", None):
            service = LangGraphService()
            assert service.config_path == Path("aegra.json")
            assert service.config is None
            assert service._graph_registry == {}
            assert service._base_graph_cache == {}

    def test_init_custom_config_path(self):
        """Test initialization with custom config path"""
        custom_path = "custom.json"
        # Explicit path passed to constructor overrides everything
        service = LangGraphService(custom_path)
        assert service.config_path == Path(custom_path)
        assert service.config is None
        assert service._graph_registry == {}
        assert service._base_graph_cache == {}

    def test_init_absolute_path(self):
        """Test initialization with absolute path"""
        absolute_path = "/absolute/path/config.json"
        service = LangGraphService(absolute_path)
        assert service.config_path == Path(absolute_path)


class TestLangGraphServiceConfig:
    """Test configuration loading and management"""

    @pytest.mark.asyncio
    async def test_initialize_env_var_override(self):
        """Test config loading with AEGRA_CONFIG env var"""
        config_data = {"graphs": {"test": "./graphs/test.py:graph"}}
        env_path = "/env/path/config.json"

        # A sibling test reloads aegra_api.settings, so patch the settings
        # object aegra_api.config actually holds (#512).
        with (
            patch.object(config_module.settings.app, "AEGRA_CONFIG", env_path),
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.open", mock_open(read_data=json.dumps(config_data))),
            patch("aegra_api.services.langgraph_service.LangGraphService._ensure_default_assistants"),
            patch("aegra_api.services.langgraph_service.LangGraphService._load_all_graph_modules"),
        ):
            service = LangGraphService()
            await service.initialize()

            assert service.config == config_data
            assert service.config_path == Path(env_path)

    @pytest.mark.asyncio
    async def test_initialize_explicit_path_exists(self):
        """Test config loading with existing explicit path"""
        config_data = {"graphs": {"test": "./graphs/test.py:graph"}}

        # Even if config is set, explicit path (arg) should win
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.open", mock_open(read_data=json.dumps(config_data))),
            patch("aegra_api.services.langgraph_service.LangGraphService._ensure_default_assistants"),
            patch("aegra_api.services.langgraph_service.LangGraphService._load_all_graph_modules"),
        ):
            service = LangGraphService("explicit.json")
            await service.initialize()

            assert service.config == config_data
            assert service.config_path == Path("explicit.json")

    @pytest.mark.asyncio
    async def test_initialize_aegra_json_fallback(self):
        """Test config loading with aegra.json fallback"""
        config_data = {"graphs": {"test": "./graphs/test.py:graph"}}

        # Ensure AEGRA_CONFIG is None so it falls back to default
        with (
            patch.object(settings.app, "AEGRA_CONFIG", None),
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.open", mock_open(read_data=json.dumps(config_data))),
            patch("aegra_api.services.langgraph_service.LangGraphService._ensure_default_assistants"),
            patch("aegra_api.services.langgraph_service.LangGraphService._load_all_graph_modules"),
        ):
            service = LangGraphService()
            await service.initialize()

            assert service.config == config_data
            assert service.config_path == Path("aegra.json")

    @pytest.mark.asyncio
    async def test_initialize_langgraph_json_fallback(self):
        """Test config loading with langgraph.json fallback"""
        config_data = {"graphs": {"test": "./graphs/test.py:graph"}}

        # Ensure AEGRA_CONFIG is None
        with (
            patch.object(settings.app, "AEGRA_CONFIG", None),
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.open", mock_open(read_data=json.dumps(config_data))),
            patch("aegra_api.services.langgraph_service.LangGraphService._ensure_default_assistants"),
            patch("aegra_api.services.langgraph_service.LangGraphService._load_all_graph_modules"),
        ):
            service = LangGraphService()
            await service.initialize()

            assert service.config == config_data
            # Since we mock exists=True, logic finds aegra.json first in this mock setup
            assert service.config_path == Path("aegra.json")

    @pytest.mark.asyncio
    async def test_initialize_no_config_file_found(self):
        """Test error when no config file is found"""
        with (
            patch.object(settings.app, "AEGRA_CONFIG", None),
            patch("pathlib.Path.exists", return_value=False),
        ):
            service = LangGraphService()

            with pytest.raises(ValueError, match="Configuration file not found"):
                await service.initialize()

    @pytest.mark.asyncio
    async def test_initialize_invalid_json(self):
        """Test error with invalid JSON config"""
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.open", mock_open(read_data="invalid json")),
        ):
            service = LangGraphService()

            with pytest.raises(json.JSONDecodeError):
                await service.initialize()

    def test_get_config(self):
        """Test getting loaded configuration"""
        service = LangGraphService()
        service.config = {"test": "value"}

        assert service.get_config() == {"test": "value"}

    def test_get_config_none(self):
        """Test getting config when not loaded"""
        service = LangGraphService()

        assert service.get_config() is None

    def test_get_dependencies(self):
        """Test getting dependencies from config"""
        service = LangGraphService()
        service.config = {"dependencies": ["dep1", "dep2"]}

        assert service.get_dependencies() == ["dep1", "dep2"]

    def test_get_dependencies_none(self):
        """Test getting dependencies when config is None"""
        service = LangGraphService()

        # The method should handle None config gracefully
        result = service.get_dependencies()
        assert result == []

    def test_get_dependencies_missing_key(self):
        """Test getting dependencies when key is missing"""
        service = LangGraphService()
        service.config = {}

        assert service.get_dependencies() == []


class TestLoadGraphRegistry:
    """Tests for supported graph configuration forms and validation."""

    def test_loads_legacy_string_entry(self) -> None:
        service = LangGraphService()
        service.config = {"graphs": {"agent": "./graphs/agent.py:graph"}}

        service._load_graph_registry()

        assert service._graph_registry["agent"] == {
            "file_path": "./graphs/agent.py",
            "export_name": "graph",
        }

    def test_loads_object_entry_with_description(self) -> None:
        service = LangGraphService()
        service.config = {
            "graphs": {
                "agent": {
                    "path": "./graphs/agent.py:graph",
                    "description": "ReAct agent with tools",
                }
            }
        }

        service._load_graph_registry()

        assert service._graph_registry["agent"] == {
            "file_path": "./graphs/agent.py",
            "export_name": "graph",
            "description": "ReAct agent with tools",
        }

    def test_loads_object_entry_without_description(self) -> None:
        service = LangGraphService()
        service.config = {"graphs": {"agent": {"path": "./graphs/agent.py:graph"}}}

        service._load_graph_registry()

        assert service._graph_registry["agent"] == {
            "file_path": "./graphs/agent.py",
            "export_name": "graph",
        }

    def test_treats_null_description_as_absent(self) -> None:
        service = LangGraphService()
        service.config = {"graphs": {"agent": {"path": "./graphs/agent.py:graph", "description": None}}}

        service._load_graph_registry()

        assert service._graph_registry["agent"] == {
            "file_path": "./graphs/agent.py",
            "export_name": "graph",
        }

    @pytest.mark.parametrize(
        ("graph_config", "message"),
        [
            ({"description": "Missing path"}, "missing required 'path'"),
            ({"path": 42}, "field 'path' must be a string"),
            ({"path": "./agent.py:graph", "description": 42}, "field 'description' must be a string"),
            (42, "configuration must be a string or object"),
            ({"path": "./agent.py"}, "Invalid graph path format"),
            ({"path": ":graph"}, "Invalid graph path format"),
            ({"path": "./agent.py:"}, "Invalid graph path format"),
        ],
    )
    def test_rejects_invalid_graph_entry(self, graph_config: object, message: str) -> None:
        service = LangGraphService()
        service.config = {"graphs": {"broken": graph_config}}

        with pytest.raises(ValueError, match=message):
            service._load_graph_registry()

    def test_rejects_non_object_graphs_section(self) -> None:
        service = LangGraphService()
        service.config = {"graphs": ["./graphs/agent.py:graph"]}

        with pytest.raises(ValueError, match="field 'graphs' must be an object"):
            service._load_graph_registry()


class TestLangGraphServiceGraphs:
    """Test graph management"""

    @pytest.mark.asyncio
    async def test_get_graph_for_validation_success(self):
        """Test successful graph retrieval for validation"""
        service = LangGraphService()
        service._graph_registry = {"test_graph": {"file_path": "test.py", "export_name": "graph"}}
        # Create a DummyStateGraph subclass so isinstance check uses compile path
        import aegra_api.services.langgraph_service as lgs_module

        class DummyStateGraph(lgs_module.StateGraph):
            def __init__(self):
                pass

        mock_graph = DummyStateGraph()
        mock_compiled_graph = Mock()

        with patch.object(service, "_load_graph_from_file", return_value=mock_graph) as mock_load:
            # Mock graph compilation (validation path compiles without checkpointer)
            mock_graph.compile = Mock(return_value=mock_compiled_graph)

            result = await service.get_graph_for_validation("test_graph")

            assert result == mock_compiled_graph
            mock_load.assert_called_once_with("test_graph", service._graph_registry["test_graph"])
            mock_graph.compile.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_get_graph_context_manager(self):
        """Test get_graph as context manager yields graph with checkpointer/store"""
        service = LangGraphService()
        service._graph_registry = {"test_graph": {"file_path": "test.py", "export_name": "graph"}}

        # Create a mock base graph that supports copy()
        mock_base_graph = Mock()
        mock_copy = Mock()
        mock_base_graph.copy = Mock(return_value=mock_copy)

        # Put in base cache to skip loading
        service._base_graph_cache = {"test_graph": mock_base_graph}

        with patch("aegra_api.core.database.db_manager") as mock_db_manager:
            mock_db_manager.get_checkpointer = Mock(return_value="checkpointer")
            mock_db_manager.get_store = Mock(return_value="store")

            async with service.get_graph("test_graph") as graph:
                assert graph == mock_copy
                mock_base_graph.copy.assert_called_once()
                call_kwargs = mock_base_graph.copy.call_args[1]["update"]
                assert call_kwargs["checkpointer"] == "checkpointer"
                assert call_kwargs["store"] == "store"
                assert "config" in call_kwargs

    @pytest.mark.asyncio
    async def test_get_graph_not_found(self):
        """Test error when graph not found in registry"""
        service = LangGraphService()
        service._graph_registry = {}

        with pytest.raises(ValueError, match="Graph not found: missing_graph"):
            await service.get_graph_for_validation("missing_graph")

    @pytest.mark.asyncio
    async def test_get_base_graph_cached(self):
        """Test returning cached base graph"""
        service = LangGraphService()
        service._graph_registry = {"test_graph": {"file_path": "test.py", "export_name": "graph"}}

        cached_graph = Mock()
        service._base_graph_cache = {"test_graph": cached_graph}

        result = await service._get_base_graph("test_graph")

        assert result == cached_graph

    @pytest.mark.asyncio
    async def test_load_graph_from_file_success(self):
        """Test successful graph loading from file (non-callable graph object)"""
        service = LangGraphService()

        mock_module = Mock()
        mock_graph = object()  # Simple non-callable object
        mock_module.test_graph = mock_graph

        with (
            patch("importlib.util.spec_from_file_location") as mock_spec,
            patch("importlib.util.module_from_spec") as mock_module_from_spec,
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.resolve", return_value=Path("/absolute/test.py")),
        ):
            mock_spec.return_value = Mock()
            mock_spec.return_value.loader = Mock()
            mock_module_from_spec.return_value = mock_module

            graph_info = {"file_path": "test.py", "export_name": "test_graph"}

            result = await service._load_graph_from_file("test_graph", graph_info)

            assert result is mock_graph

    @pytest.mark.asyncio
    async def test_load_graph_from_file_async_factory(self):
        """Test graph loading with async factory function"""
        service = LangGraphService()

        mock_module = Mock()
        mock_graph = object()

        # Async factory function
        async def async_factory():
            return mock_graph

        mock_module.test_graph = async_factory

        with (
            patch("importlib.util.spec_from_file_location") as mock_spec,
            patch("importlib.util.module_from_spec") as mock_module_from_spec,
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.resolve", return_value=Path("/absolute/test.py")),
        ):
            mock_spec.return_value = Mock()
            mock_spec.return_value.loader = Mock()
            mock_module_from_spec.return_value = mock_module

            graph_info = {"file_path": "test.py", "export_name": "test_graph"}

            result = await service._load_graph_from_file("test_graph", graph_info)

            assert result is mock_graph

    @pytest.mark.asyncio
    async def test_load_graph_from_file_not_found(self):
        """Test error when graph file not found"""
        service = LangGraphService()

        with patch("pathlib.Path.exists", return_value=False):
            graph_info = {"file_path": "missing.py", "export_name": "graph"}

            with pytest.raises(ValueError, match="Graph file not found"):
                await service._load_graph_from_file("test_graph", graph_info)

    @pytest.mark.asyncio
    async def test_load_graph_from_file_import_failure(self):
        """Test error when graph import fails"""
        service = LangGraphService()

        with (
            patch("importlib.util.spec_from_file_location", return_value=None),
            patch("pathlib.Path.exists", return_value=True),
        ):
            graph_info = {"file_path": "test.py", "export_name": "graph"}

            with pytest.raises(ValueError, match="Failed to load graph module"):
                await service._load_graph_from_file("test_graph", graph_info)

    @pytest.mark.asyncio
    async def test_load_graph_from_file_export_not_found(self):
        """Test error when export not found in module"""
        service = LangGraphService()

        mock_module = Mock()
        # Don't set the export_name attribute
        del mock_module.missing_export  # Ensure it doesn't exist

        with (
            patch("importlib.util.spec_from_file_location") as mock_spec,
            patch("importlib.util.module_from_spec", return_value=mock_module),
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.resolve", return_value=Path("/absolute/test.py")),
        ):
            mock_spec.return_value = Mock()
            mock_spec.return_value.loader = Mock()

            graph_info = {"file_path": "test.py", "export_name": "missing_export"}

            with pytest.raises(ValueError, match="Graph export not found"):
                await service._load_graph_from_file("test_graph", graph_info)

    @pytest.mark.asyncio
    async def test_load_graph_from_file_registers_module_in_sys_modules(self) -> None:
        """Test that dynamically loaded module is registered in sys.modules before execution.

        This is required for dataclasses, pickle, typing.get_type_hints, and
        other stdlib features that rely on module introspection via sys.modules.
        """
        service = LangGraphService()

        mock_module = Mock()
        mock_graph = object()
        mock_module.graph = mock_graph

        recorded_modules: dict[str, bool] = {}

        def fake_exec_module(mod: object) -> None:
            # At exec time the module must already be in sys.modules
            recorded_modules["present"] = "graphs.test_dc" in sys.modules

        mock_loader = Mock()
        mock_loader.exec_module = fake_exec_module

        mock_spec = Mock()
        mock_spec.name = "graphs.test_dc"
        mock_spec.loader = mock_loader

        with (
            patch("importlib.util.spec_from_file_location", return_value=mock_spec),
            patch("importlib.util.module_from_spec", return_value=mock_module),
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.resolve", return_value=Path("/absolute/test.py")),
        ):
            graph_info = {"file_path": "test.py", "export_name": "graph"}
            try:
                await service._load_graph_from_file("test_dc", graph_info)
            finally:
                sys.modules.pop("graphs.test_dc", None)

        assert recorded_modules["present"] is True

    @pytest.mark.asyncio
    async def test_load_graph_from_file_cleans_sys_modules_on_exec_error(self) -> None:
        """Test that module is removed from sys.modules when exec_module raises."""
        service = LangGraphService()

        mock_module = Mock()
        module_name = "graphs.test_fail"

        mock_loader = Mock()
        mock_loader.exec_module.side_effect = SyntaxError("bad code")

        mock_spec = Mock()
        mock_spec.name = module_name
        mock_spec.loader = mock_loader

        with (
            patch("importlib.util.spec_from_file_location", return_value=mock_spec),
            patch("importlib.util.module_from_spec", return_value=mock_module),
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.resolve", return_value=Path("/absolute/test.py")),
        ):
            graph_info = {"file_path": "test.py", "export_name": "graph"}

            with pytest.raises(SyntaxError, match="bad code"):
                await service._load_graph_from_file("test_fail", graph_info)

        assert module_name not in sys.modules

    @pytest.mark.asyncio
    async def test_load_graph_from_file_with_dataclass(self, tmp_path: Path) -> None:
        """Test that a graph module containing a dataclass loads without errors.

        Regression test for: https://github.com/aegra/aegra/issues/197
        Dataclasses require the module to be in sys.modules during class creation.
        """
        graph_file = tmp_path / "dc_graph.py"
        graph_file.write_text(
            "from dataclasses import dataclass\n"
            "\n"
            "@dataclass\n"
            "class MyState:\n"
            "    name: str = 'test'\n"
            "\n"
            "graph = MyState()\n"
        )

        service = LangGraphService()

        graph_info = {"file_path": str(graph_file), "export_name": "graph"}
        try:
            result = await service._load_graph_from_file("dc_graph", graph_info)
            assert result.name == "test"  # type: ignore[attr-defined]
        finally:
            sys.modules.pop("graphs.dc_graph", None)

    def test_list_graphs(self):
        """Test listing available graphs"""
        service = LangGraphService()
        service._graph_registry = {
            "graph1": {"file_path": "path1.py"},
            "graph2": {"file_path": "path2.py"},
        }

        result = service.list_graphs()

        assert result == {"graph1": "path1.py", "graph2": "path2.py"}

    def test_list_graphs_empty(self):
        """Test listing graphs when registry is empty"""
        service = LangGraphService()
        service._graph_registry = {}

        result = service.list_graphs()

        assert result == {}


class TestLangGraphServiceCache:
    """Test cache management"""

    def test_invalidate_cache_specific_graph(self):
        """Test invalidating cache for specific graph"""
        service = LangGraphService()
        service._base_graph_cache = {"graph1": Mock(), "graph2": Mock()}

        service.invalidate_cache("graph1")

        assert "graph1" not in service._base_graph_cache
        assert "graph2" in service._base_graph_cache

    def test_invalidate_cache_specific_graph_not_found(self):
        """Test invalidating cache for non-existent graph"""
        service = LangGraphService()
        service._base_graph_cache = {"graph1": Mock()}

        # Should not raise error
        service.invalidate_cache("missing_graph")

        assert "graph1" in service._base_graph_cache

    def test_invalidate_cache_all(self):
        """Test invalidating entire cache"""
        service = LangGraphService()
        service._base_graph_cache = {"graph1": Mock(), "graph2": Mock()}

        service.invalidate_cache()

        assert service._base_graph_cache == {}

    def test_invalidate_cache_empty(self):
        """Test invalidating empty cache"""
        service = LangGraphService()
        service._base_graph_cache = {}

        # Should not raise error
        service.invalidate_cache()

        assert service._base_graph_cache == {}


@pytest.mark.asyncio
async def test_get_base_graph_compiles_stategraph(monkeypatch):
    """Test that _get_base_graph compiles StateGraph without checkpointer"""
    service = LangGraphService()
    service._graph_registry["g1"] = {"file_path": "f", "export_name": "g"}

    # Dummy StateGraph-like object that exposes compile()
    import aegra_api.services.langgraph_service as lgs_module

    class DummyStateGraph(lgs_module.StateGraph):
        def __init__(self):
            pass

        def compile(self):
            return "compiled_base"

    async def fake_load(self, graph_id, info):
        return DummyStateGraph()

    monkeypatch.setattr(LangGraphService, "_load_graph_from_file", fake_load)

    # Call _get_base_graph and verify compile path
    compiled = await service._get_base_graph("g1")
    assert compiled == "compiled_base"


@pytest.mark.asyncio
async def test_get_graph_context_manager_injects_checkpointer(monkeypatch):
    """Test that get_graph context manager injects checkpointer/store"""
    service = LangGraphService()
    service._graph_registry["g2"] = {"file_path": "f", "export_name": "g"}

    class Precompiled:
        config: dict = {}

        def copy(self, update=None):
            return f"copied:{update.get('checkpointer')}:{update.get('store')}"

    # Pre-populate base cache
    service._base_graph_cache["g2"] = Precompiled()

    class FakeDBManager2:
        def get_checkpointer(self):
            return "cp2"

        def get_store(self):
            return "store2"

    import aegra_api.core.database as dbmod

    monkeypatch.setattr(dbmod, "db_manager", FakeDBManager2())

    async with service.get_graph("g2") as graph:
        assert graph == "copied:cp2:store2"


class _NoDeepcopyHandler(BaseCallbackHandler):
    """Stands in for handlers like Langfuse's, whose clients deepcopy cannot rebuild."""

    def __deepcopy__(self, memo: dict[int, Any]) -> "_NoDeepcopyHandler":
        raise TypeError("handler cannot be deep-copied")


def _compiled_graph() -> Pregel:
    builder = StateGraph(MessagesState)
    builder.add_node("noop", lambda state: {})
    builder.add_edge(START, "noop")
    return builder.compile()


@pytest.mark.asyncio
async def test_get_graph_keeps_persistence_when_config_has_non_copyable_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = _NoDeepcopyHandler()
    base = _compiled_graph().with_config(callbacks=[handler], metadata={"team": "a"})
    service = LangGraphService()
    service._graph_registry["cb"] = {"file_path": "f", "export_name": "g"}
    service._base_graph_cache["cb"] = base
    checkpointer = InMemorySaver()

    class FakeDBManager:
        def get_checkpointer(self) -> InMemorySaver:
            return checkpointer

        def get_store(self) -> None:
            return None

    monkeypatch.setattr(dbmod, "db_manager", FakeDBManager())

    async with service.get_graph("cb") as graph:
        assert graph.checkpointer is checkpointer
        assert graph.config["callbacks"][0] is handler
        assert graph.config["metadata"] == {"team": "a"}
        assert graph.config["metadata"] is not base.config["metadata"]


def test_copy_graph_config_copies_callback_manager_but_shares_its_handlers() -> None:
    handler = _NoDeepcopyHandler()
    inheritable = _NoDeepcopyHandler()
    manager = CallbackManager(handlers=[handler], inheritable_handlers=[inheritable], tags=["a"])

    copied = _copy_graph_config({"callbacks": manager})

    assert copied is not None
    copied_manager = copied["callbacks"]
    assert isinstance(copied_manager, CallbackManager)
    assert copied_manager is not manager
    assert copied_manager.handlers[0] is handler
    assert copied_manager.inheritable_handlers[0] is inheritable
    copied_manager.add_tags(["b"])
    assert manager.tags == ["a"]


def test_copy_graph_config_keeps_cycles_and_shared_containers_in_the_copy() -> None:
    deps: dict[str, Any] = {}
    deps["cycle"] = [deps]
    copied = _copy_graph_config({"configurable": {"a": deps, "b": deps}})
    assert copied is not None
    config = copied["configurable"]
    assert config["a"] is not deps
    assert config["a"]["cycle"][0] is config["a"] is config["b"]


def test_copy_graph_config_isolates_containers_but_shares_values_deepcopy_cannot_copy() -> None:
    lock = threading.Lock()
    config: RunnableConfig = {"metadata": {"team": "a"}, "tags": ["x"], "configurable": {"lock": lock}}

    copied = _copy_graph_config(config)

    assert copied is not None
    assert copied["configurable"]["lock"] is lock
    assert copied == config
    copied["metadata"]["run_id"] = "run-1"
    copied["tags"].append("y")
    assert config["metadata"] == {"team": "a"}
    assert config["tags"] == ["x"]


class TestSetupDependencies:
    """Tests for _setup_dependencies() method"""

    def test_setup_dependencies_adds_paths(self, tmp_path):
        """Test that dependencies are added to sys.path"""
        import sys

        # Create a test dependency directory
        dep_dir = tmp_path / "my_utils"
        dep_dir.mkdir()

        # Create config with dependency
        config = {"graphs": {}, "dependencies": [str(dep_dir)]}

        service = LangGraphService()
        service.config = config
        service.config_path = tmp_path / "aegra.json"

        original_path = sys.path.copy()

        try:
            service._setup_dependencies()
            assert str(dep_dir) in sys.path
        finally:
            sys.path = original_path

    def test_setup_dependencies_relative_path(self, tmp_path):
        """Test that relative paths are resolved from config directory"""
        import sys

        # Create structure: config_dir/shared_utils/
        config_dir = tmp_path / "project"
        config_dir.mkdir()
        utils_dir = config_dir / "shared_utils"
        utils_dir.mkdir()

        config = {"graphs": {}, "dependencies": ["./shared_utils"]}

        service = LangGraphService()
        service.config = config
        service.config_path = config_dir / "aegra.json"

        original_path = sys.path.copy()

        try:
            service._setup_dependencies()
            assert str(utils_dir) in sys.path
        finally:
            sys.path = original_path

    def test_setup_dependencies_missing_path_warns(self, tmp_path, caplog, capsys):
        """Test that missing dependency paths log a warning"""
        config = {"graphs": {}, "dependencies": ["./nonexistent"]}

        service = LangGraphService()
        service.config = config
        service.config_path = tmp_path / "aegra.json"

        with caplog.at_level("WARNING"):
            service._setup_dependencies()

        # structlog may output to stdout (dev) or caplog (CI), check both
        captured = capsys.readouterr()
        assert "does not exist" in caplog.text or "does not exist" in captured.out

    def test_setup_dependencies_empty_config(self):
        """Test that empty dependencies is handled gracefully"""
        config = {"graphs": {}}

        service = LangGraphService()
        service.config = config
        service.config_path = Path("aegra.json")

        # Should not raise
        service._setup_dependencies()

    def test_setup_dependencies_no_duplicates(self, tmp_path):
        """Test that paths are not added twice to sys.path"""
        import sys

        # Create a test dependency directory
        dep_dir = tmp_path / "my_utils"
        dep_dir.mkdir()

        config = {"graphs": {}, "dependencies": [str(dep_dir)]}

        service = LangGraphService()
        service.config = config
        service.config_path = tmp_path / "aegra.json"

        original_path = sys.path.copy()

        try:
            # Call twice
            service._setup_dependencies()
            service._setup_dependencies()

            # Should only appear once
            count = sys.path.count(str(dep_dir))
            assert count == 1
        finally:
            sys.path = original_path

    def test_setup_dependencies_preserves_order(self, tmp_path):
        """Test that dependencies are added in config order (first = highest priority)"""
        import sys

        # Create test dependency directories
        dep1 = tmp_path / "dep1"
        dep1.mkdir()
        dep2 = tmp_path / "dep2"
        dep2.mkdir()

        config = {"graphs": {}, "dependencies": [str(dep1), str(dep2)]}

        service = LangGraphService()
        service.config = config
        service.config_path = tmp_path / "aegra.json"

        original_path = sys.path.copy()

        try:
            service._setup_dependencies()

            # dep2 should be inserted first (index 0), then dep1 at index 0
            # So dep1 should be before dep2 in sys.path
            idx1 = sys.path.index(str(dep1))
            idx2 = sys.path.index(str(dep2))
            assert idx1 < idx2  # dep1 has higher priority (lower index)
        finally:
            sys.path = original_path
