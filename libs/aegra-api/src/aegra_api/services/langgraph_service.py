"""LangGraph integration service.

Architecture:
- Base graph definitions are cached (safe, immutable)
- Each request gets a fresh graph copy with checkpointer/store injected
- Factory graphs are rebuilt per-request with the appropriate ServerRuntime
- Thread-safe by design without locks
"""

import asyncio
import copy
import importlib.util
import inspect
import json
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NotRequired, TypedDict, TypeVar, cast
from uuid import uuid5

import structlog
from langchain_core.callbacks import BaseCallbackManager
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import StateGraph
from langgraph.pregel import Pregel
from langgraph.store.base import BaseStore
from langgraph_sdk.auth.types import BaseUser
from sqlalchemy import func, select

from aegra_api.constants import ASSISTANT_NAMESPACE_UUID, SYSTEM_USER_ID
from aegra_api.core.active_runs import RunAttempt
from aegra_api.core.auth_middleware import auth_module_configured
from aegra_api.core.orm import Assistant as AssistantORM
from aegra_api.core.orm import AssistantVersion as AssistantVersionORM
from aegra_api.core.orm import get_session
from aegra_api.models.auth import User
from aegra_api.observability.base import (
    get_tracing_callbacks,
    get_tracing_metadata,
)
from aegra_api.services.graph_factory import (
    AccessContext,
    build_server_runtime,
    classify_factory,
    clear_factory_registry,
    coerce_context,
    generate_graph,
    invoke_factory,
    is_factory,
)
from aegra_api.services.worker_checkpointer import WorkerCheckpointer
from aegra_api.utils.run_utils import (
    AUTH_USER_CONFIG_KEYS,
    SERVER_OWNED_CONFIG_KEYS,
    USER_SHORTHAND_KEYS,
    checkpoint_coordinates,
    sanitize_client_config,
)

State = TypeVar("State")
logger = structlog.get_logger(__name__)


class GraphConfigEntry(TypedDict):
    """Object form of a graph configuration entry."""

    path: str
    description: NotRequired[str | None]


class GraphRegistryEntry(TypedDict):
    """Normalized graph metadata used by graph consumers."""

    file_path: str
    export_name: str
    description: NotRequired[str]


def _module_name_for(graph_id: str) -> str:
    """Return a safe ``sys.modules`` key for a dynamically loaded graph.

    Sanitises the *graph_id* so it cannot shadow real packages (e.g. ``os.path``,
    ``json``) by replacing dots, slashes, and hyphens with underscores and
    placing the result under a private ``aegra_graphs.`` namespace.
    """
    safe_id = graph_id.replace(".", "_").replace("/", "_").replace("-", "_")
    return f"aegra_graphs.{safe_id}"


def _copy_config_value(value: Any, memo: dict[int, Any]) -> Any:
    if id(value) in memo:
        return memo[id(value)]
    if isinstance(value, dict):
        mapping: dict[Any, Any] = {}
        memo[id(value)] = mapping
        for key, item in value.items():
            mapping[key] = _copy_config_value(item, memo)
        return mapping
    if isinstance(value, list):
        items: list[Any] = []
        memo[id(value)] = items
        items.extend(_copy_config_value(item, memo) for item in value)
        return items
    if isinstance(value, BaseCallbackManager):
        return copy.deepcopy(value, memo)
    # Runs merge into config containers, not into the objects they hold, and locks or clients cannot be copied.
    return value


def _copy_graph_config(config: RunnableConfig | None) -> RunnableConfig | None:
    """Copy a graph's config containers and callback managers, sharing every other value."""
    if not config:
        return config
    callbacks = config.get("callbacks")
    handlers = (
        [*callbacks.handlers, *callbacks.inheritable_handlers] if isinstance(callbacks, BaseCallbackManager) else []
    )
    # Handlers like Langfuse's hold clients deepcopy cannot rebuild; pre-seeding the memo reuses them as-is.
    return cast(RunnableConfig, _copy_config_value(config, {id(handler): handler for handler in handlers}))


def _bind_persistence(
    graph: Pregel,
    *,
    graph_id: str,
    checkpointer: AsyncPostgresSaver,
    store: BaseStore,
    config: dict[str, Any] | None,
    factory: bool,
) -> Pregel:
    worker = isinstance(checkpointer, WorkerCheckpointer)
    update: dict[str, Any] = {"checkpointer": checkpointer, "store": store}
    try:
        # Pregel.copy is shallow. A cached graph or a factory returning a shared
        # definition must not inherit metadata written by a previous worker.
        if worker or not factory:
            update["config"] = _copy_graph_config(graph.config)
        bound = graph.copy(update=update)
    except (AttributeError, TypeError, ValueError, RuntimeError, copy.Error) as exc:
        if worker:
            raise RuntimeError(f"Graph '{graph_id}' cannot install the worker checkpointer") from exc
        logger.warning(
            "graph_checkpointer_injection_failed",
            graph_id=graph_id,
            exc=str(exc),
            msg="Graph does not support checkpointer injection; running without persistence",
        )
        return graph

    if worker:
        if bound is graph or not isinstance(bound, Pregel) or bound.checkpointer is not checkpointer:
            raise RuntimeError(f"Graph '{graph_id}' did not retain the worker checkpointer on a fresh copy")
        # A custom resolver can ignore the injected saver or change it between a
        # preflight check and invocation. Require LangGraph's own selection path.
        for hook in ("_defaults", "_resolve_checkpointer", "_apply_checkpointer_allowlist"):
            expected = getattr(Pregel, hook, None)
            if not callable(expected):
                raise RuntimeError(f"Unsupported LangGraph version: worker checkpointer requires Pregel.{hook}")
            if inspect.getattr_static(bound, hook, None) is not expected:
                raise RuntimeError(f"Graph '{graph_id}' overrides worker checkpointer selection")
        # LangGraph gives a parent graph's configurable override precedence over
        # graph.checkpointer. Root shorthand is also folded into configurable.
        for source in (bound.config, config):
            if source and (
                "__pregel_checkpointer" in source or "__pregel_checkpointer" in (source.get("configurable") or {})
            ):
                raise RuntimeError(f"Graph '{graph_id}' overrides the worker checkpointer")
    return bound


def _parse_graph_config_entry(graph_id: str, graph_config: object) -> GraphRegistryEntry:
    """Validate and normalize one graph configuration entry."""
    description: str | None = None
    if isinstance(graph_config, str):
        graph_path = graph_config
    elif isinstance(graph_config, dict):
        graph_config_data = cast(dict[str, object], graph_config)
        if "path" not in graph_config_data:
            raise ValueError(f"Graph '{graph_id}' configuration is missing required 'path'")
        graph_path = graph_config_data["path"]
        if not isinstance(graph_path, str):
            raise ValueError(f"Graph '{graph_id}' field 'path' must be a string")
        raw_description = graph_config_data.get("description")
        if raw_description is not None and not isinstance(raw_description, str):
            raise ValueError(f"Graph '{graph_id}' field 'description' must be a string or null")
        description = raw_description
    else:
        raise ValueError(f"Graph '{graph_id}' configuration must be a string or object")

    if ":" not in graph_path:
        raise ValueError(f"Invalid graph path format for '{graph_id}': {graph_path}")

    file_path, export_name = graph_path.split(":", 1)
    if not file_path or not export_name:
        raise ValueError(f"Invalid graph path format for '{graph_id}': {graph_path}")
    registry_entry = GraphRegistryEntry(file_path=file_path, export_name=export_name)
    if description is not None:
        registry_entry["description"] = description
    return registry_entry


class LangGraphService:
    """Service to work with LangGraph CLI configuration and graphs.

    Architecture:
    - Caches base graph definitions (raw StateGraph/Pregel before checkpointer)
    - Yields fresh copies per-request with checkpointer/store injected
    - Thread-safe without locks via immutable cached state
    """

    def __init__(self, config_path: str | None = None) -> None:
        self.config_path = Path(config_path) if config_path else Path("aegra.json")
        self._explicit_config = config_path is not None
        self.config: dict[str, Any] | None = None
        self._graph_registry: dict[str, GraphRegistryEntry] = {}
        # Cache for base graph definitions (without checkpointer/store).
        # For factory graphs, this holds the default-compiled graph (for schema extraction).
        self._base_graph_cache: dict[str, Pregel] = {}
        # Factory callables — stored alongside the base cache so they can be
        # invoked per-request with the appropriate ServerRuntime/config.
        self._graph_factories: dict[str, Callable] = {}

    async def initialize(self) -> None:
        """Load configuration file and setup graph registry.

        Resolution order:
        1) Explicit config_path passed to constructor (if it exists)
        2) Shared resolution (AEGRA_CONFIG env var → aegra.json → langgraph.json)
        """
        from aegra_api.config import _resolve_config_path

        # 1) Explicit path wins if provided and exists
        if self._explicit_config and self.config_path.exists():
            resolved_path = self.config_path
        # 2) Otherwise use shared resolution (warn if explicit path was missing)
        else:
            if self._explicit_config:
                logger.warning(f"Explicit config path '{self.config_path}' not found, falling back to config discovery")
            resolved_path = _resolve_config_path()

        if not resolved_path or not resolved_path.exists():
            raise ValueError(
                "Configuration file not found. Expected one of: AEGRA_CONFIG path, ./aegra.json, or ./langgraph.json"
            )

        self.config_path = resolved_path

        with self.config_path.open() as f:
            self.config = json.load(f)

        # Setup dependency paths before loading graphs
        self._setup_dependencies()

        # Load graph registry from config
        self._load_graph_registry()

        # Eagerly load all graph modules so factory graphs are classified
        # before the first request arrives.  This populates _graph_factories
        # (and _base_graph_cache for static graphs) without calling factory
        # functions with empty user/config — fixing the bug where the first
        # request would fall through to the static path and get a graph
        # compiled with user=None.
        await self._load_all_graph_modules()

        # Pre-register assistants for each graph using deterministic UUIDs so
        # clients can pass graph_id directly.
        await self._ensure_default_assistants()

    def _load_graph_registry(self) -> None:
        """Load graph definitions from aegra.json"""
        if self.config is None:
            raise ValueError("Configuration not loaded")
        raw_graphs_config = self.config.get("graphs", {})
        if not isinstance(raw_graphs_config, dict):
            raise ValueError("Configuration field 'graphs' must be an object")
        graphs_config = cast(dict[str, str | GraphConfigEntry], raw_graphs_config)

        # Detect graph_ids that collide after sanitisation (e.g. "a.b" and
        # "a_b" both map to aegra_graphs.a_b in sys.modules).
        seen_modules: dict[str, str] = {}
        for graph_id in graphs_config:
            mod_name = _module_name_for(graph_id)
            if mod_name in seen_modules:
                raise ValueError(
                    f"Graph IDs '{seen_modules[mod_name]}' and '{graph_id}' "
                    f"collide after sanitisation (both map to {mod_name})"
                )
            seen_modules[mod_name] = graph_id

        for graph_id, graph_config in graphs_config.items():
            self._graph_registry[graph_id] = _parse_graph_config_entry(graph_id, graph_config)

    async def _load_all_graph_modules(self) -> None:
        """Eagerly load all graph modules, classifying factories without calling them.

        For static graphs, the compiled graph is cached in ``_base_graph_cache``.
        For factory graphs, the callable is stored in ``_graph_factories`` for
        per-request invocation — the factory is NOT called here, so no graph is
        compiled with ``user=None``.
        """
        for graph_id, graph_info in self._graph_registry.items():
            raw_graph = await self._load_graph_from_file(graph_id, graph_info)
            if raw_graph is not None:
                # Static graph — compile and cache
                if isinstance(raw_graph, StateGraph):
                    logger.info("compiling_graph", graph_id=graph_id)
                    raw_graph = raw_graph.compile()
                self._base_graph_cache[graph_id] = raw_graph

    def _setup_dependencies(self) -> None:
        """Add dependency paths to sys.path for graph imports.

        Supports paths from the 'dependencies' config key.
        Paths are resolved relative to the config file location.
        """
        if self.config is None:
            raise ValueError("Configuration not loaded")
        dependencies = self.config.get("dependencies", [])
        if not dependencies:
            return

        config_dir = self.config_path.parent

        # Iterate in reverse so first dependency in config has highest priority
        for dep in reversed(dependencies):
            dep_path = Path(dep)

            # Resolve relative paths from config directory
            if not dep_path.is_absolute():
                dep_path = (config_dir / dep_path).resolve()
            else:
                dep_path = dep_path.resolve()

            # Add to sys.path if exists and not already present
            path_str = str(dep_path)
            if dep_path.exists() and path_str not in sys.path:
                sys.path.insert(0, path_str)
                logger.info(f"Added dependency path to sys.path: {path_str}")
            elif not dep_path.exists():
                logger.warning(f"Dependency path does not exist: {path_str}")

    async def _ensure_default_assistants(self) -> None:
        """Create default assistants and sync their configured descriptions.

        Uses uuid5 with a fixed namespace so that the same graph_id maps
        to the same assistant_id across restarts. Idempotent.
        """
        # Fixed namespace used to derive assistant IDs from graph IDs
        NS = ASSISTANT_NAMESPACE_UUID
        session_gen = get_session()
        session = await anext(session_gen)
        try:
            for graph_id, graph_config in self._graph_registry.items():
                assistant_id = str(uuid5(NS, graph_id))
                description = graph_config.get("description", f"Default assistant for graph '{graph_id}'")
                existing = await session.scalar(
                    select(AssistantORM).where(AssistantORM.assistant_id == assistant_id).with_for_update()
                )
                if existing:
                    if existing.user_id == SYSTEM_USER_ID and existing.description != description:
                        max_version = await session.scalar(
                            select(func.max(AssistantVersionORM.version)).where(
                                AssistantVersionORM.assistant_id == assistant_id
                            )
                        )
                        new_version = max(existing.version, max_version or 0) + 1
                        now = datetime.now(UTC)
                        session.add(
                            AssistantVersionORM(
                                assistant_id=assistant_id,
                                version=new_version,
                                name=existing.name,
                                description=description,
                                graph_id=existing.graph_id,
                                config=existing.config,
                                context=existing.context,
                                metadata_dict=existing.metadata_dict,
                                created_at=now,
                            )
                        )
                        existing.description = description
                        existing.version = new_version
                        existing.updated_at = now
                    continue
                session.add(
                    AssistantORM(
                        assistant_id=assistant_id,
                        name=graph_id,
                        description=description,
                        graph_id=graph_id,
                        config={},
                        user_id=SYSTEM_USER_ID,
                        metadata_dict={"created_by": "system"},
                    )
                )
                session.add(
                    AssistantVersionORM(
                        assistant_id=assistant_id,
                        version=1,
                        name=graph_id,
                        description=description,
                        graph_id=graph_id,
                        metadata_dict={"created_by": "system"},
                    )
                )
            await session.commit()
        finally:
            await session.close()

    async def _get_base_graph(self, graph_id: str) -> Pregel:
        """Get the base compiled graph without checkpointer/store.

        Caches the compiled graph structure for reuse. This is safe because
        the base graph is immutable - we create copies with checkpointer/store
        injected per-request.

        For factory graphs whose modules were already loaded by
        ``_load_all_graph_modules``, this lazily calls the factory with
        default args to produce a base graph for schema extraction.

        @param graph_id: The graph identifier from aegra.json
        @returns: Compiled Pregel graph (without checkpointer/store)
        @raises ValueError: If graph_id not found or loading fails
        """
        if graph_id not in self._graph_registry:
            raise ValueError(f"Graph not found: {graph_id}")

        # Return cached base graph if available
        if graph_id in self._base_graph_cache:
            return self._base_graph_cache[graph_id]

        # Factory graph that was classified but never called with defaults yet.
        # Call now to produce a base graph for schema extraction.
        if graph_id in self._graph_factories:
            raw_graph = await self._call_factory_with_defaults(self._graph_factories[graph_id], graph_id)
        else:
            graph_info = self._graph_registry[graph_id]
            # Load graph from file — may return None if the module turns out
            # to be a factory (discovered during lazy loading).
            raw_graph = await self._load_graph_from_file(graph_id, graph_info)

        # _load_graph_from_file returns None for factory graphs that were
        # just discovered and stored in _graph_factories. Retry via the
        # factory path now that the callable is registered.
        if raw_graph is None and graph_id in self._graph_factories:
            raw_graph = await self._call_factory_with_defaults(self._graph_factories[graph_id], graph_id)

        if raw_graph is None:
            raise ValueError(f"Failed to load graph '{graph_id}': module did not produce a graph")

        # Compile if it's a StateGraph
        if isinstance(raw_graph, StateGraph):
            logger.info(f"🔧 Compiling graph '{graph_id}'")
            compiled_graph = raw_graph.compile()
        else:
            compiled_graph = raw_graph

        # Only cache static graphs — factory graphs must be re-invoked
        # each time so their result reflects the current user/config context.
        if graph_id not in self._graph_factories:
            self._base_graph_cache[graph_id] = compiled_graph
        return compiled_graph

    @asynccontextmanager
    async def get_graph(
        self,
        graph_id: str,
        *,
        config: dict[str, Any] | None = None,
        access_context: AccessContext = "threads.create_run",
        user: User | BaseUser | None = None,
        context: dict[str, Any] | None = None,
        attempt: RunAttempt | None = None,
    ) -> AsyncIterator[Pregel]:
        """Get a graph instance for execution with checkpointer/store injected.

        For factory graphs, the factory is invoked per-request with the
        appropriate ``ServerRuntime`` and config. For static graphs, the cached
        base graph is returned with checkpointer/store injected.

        This is a context manager that yields a fresh graph copy per-request.
        Thread-safe without locks since each request gets its own instance.

        Usage::

            async with langgraph_service.get_graph(
                "react_agent",
                config=run_config,
                access_context="threads.create_run",
                user=user,
                context=context,
            ) as graph:
                async for event in graph.astream(input, config):
                    ...

        Args:
            graph_id: The graph identifier from aegra.json.
            attempt: Worker claim to protect checkpoint writes, if executing a queued job.
            config: The ``RunnableConfig`` dict for this request.
            access_context: Why the graph is being accessed.
            user: The authenticated user (or ``None`` for anonymous access).
            context: The raw request context dict. For factories with
                ``ServerRuntime[T]``, this is coerced to ``T`` and passed
                to ``_ExecutionRuntime.context``.

        Yields:
            Compiled ``Pregel`` graph with Postgres checkpointer/store attached.

        Raises:
            ValueError: If *graph_id* not found or loading fails.
        """
        from aegra_api.core.database import db_manager

        checkpointer = db_manager.get_checkpointer()
        if attempt is not None:
            if user is None:
                raise RuntimeError("Worker checkpointing requires a user")
            checkpointer = WorkerCheckpointer(checkpointer, attempt, user.identity)
        store = db_manager.get_store()

        # Resolve the factory callable. Normally populated by
        # _load_all_graph_modules() at startup, but may be empty after
        # invalidate_cache(). In that case we re-load the module to
        # re-classify the factory without invoking it with user=None.
        factory = self._graph_factories.get(graph_id)

        if not factory and graph_id not in self._base_graph_cache:
            # Neither factory nor cached static graph — re-load from file
            # (post-invalidation path). This re-classifies factories without
            # calling _call_factory_with_defaults(user=None).
            graph_info = self._graph_registry.get(graph_id)
            if graph_info:
                await self._load_graph_from_file(graph_id, graph_info)
            factory = self._graph_factories.get(graph_id)

        if factory:
            # Factory path — invoke per-request with ServerRuntime
            run_config = config or {"configurable": {}}
            coerced_context = coerce_context(context, graph_id)
            server_runtime = build_server_runtime(
                access_context=access_context,
                store=store,
                user=user,
                context=coerced_context,
            )

            result = invoke_factory(factory, graph_id, run_config, server_runtime)

            async with generate_graph(result, graph_id) as graph_obj:
                if isinstance(graph_obj, StateGraph):
                    graph_obj = graph_obj.compile()

                yield _bind_persistence(
                    graph_obj,
                    graph_id=graph_id,
                    checkpointer=checkpointer,
                    store=store,
                    config=run_config,
                    factory=True,
                )
        else:
            base_graph = await self._get_base_graph(graph_id)
            yield _bind_persistence(
                base_graph, graph_id=graph_id, checkpointer=checkpointer, store=store, config=config, factory=False
            )

    async def get_graph_for_validation(
        self,
        graph_id: str,
        *,
        config: dict[str, Any] | None = None,
        access_context: AccessContext = "assistants.read",
        user: User | BaseUser | None = None,
    ) -> Pregel:
        """Get a graph instance for validation/schema extraction only.

        For factory graphs, the factory is invoked with the given access context
        (default ``assistants.read``) to produce a fresh graph. For static graphs,
        returns the cached base graph.

        Does NOT include checkpointer/store — use ``get_graph()`` for execution.

        Args:
            graph_id: The graph identifier from aegra.json.
            config: Optional ``RunnableConfig`` dict (passed to factory).
            access_context: Why the graph is being accessed (default: schema read).
            user: The authenticated user (or ``None`` for anonymous access).

        Returns:
            Compiled ``Pregel`` graph (without checkpointer/store).

        Raises:
            ValueError: If *graph_id* not found or loading fails.
        """
        if graph_id in self._graph_factories:
            factory = self._graph_factories[graph_id]
            run_config = config or {"configurable": {}}
            server_runtime = build_server_runtime(
                access_context=access_context,
                store=None,
                user=user,
            )

            result = invoke_factory(factory, graph_id, run_config, server_runtime)
            async with generate_graph(result, graph_id) as graph_obj:
                if isinstance(graph_obj, StateGraph):
                    graph_obj = graph_obj.compile()
                # Capture the graph before exiting the context manager.
                # For async-CM-backed factories, __aexit__ fires after this
                # block. Since validation only reads schema metadata, the
                # compiled Pregel is safe to use after CM teardown.
                validated_graph = graph_obj
            return validated_graph

        return await self._get_base_graph(graph_id)

    async def _load_graph_from_file(self, graph_id: str, graph_info: GraphRegistryEntry) -> Pregel | StateGraph | None:
        """Load graph from filesystem.

        Paths are resolved relative to the config file's directory.

        For callable exports, the function inspects the signature to detect
        factory patterns. 0-arg factories are called once at load time.
        Config/runtime factories are registered in ``_graph_factories`` for
        per-request invocation and ``None`` is returned — no default-args
        call is made here, so factory graphs are never compiled with
        ``user=None`` at startup.

        Args:
            graph_id: The graph identifier from aegra.json.
            graph_info: Dict with ``file_path`` and ``export_name`` keys.

        Returns:
            A compiled ``Pregel`` or uncompiled ``StateGraph`` for static
            graphs, or ``None`` for factory graphs (the factory is stored
            in ``_graph_factories`` instead).

        Raises:
            ValueError: If the file or export is not found.
        """
        raw_path = graph_info["file_path"]
        file_path = Path(raw_path)

        # Resolve relative paths from config file directory
        if not file_path.is_absolute():
            file_path = (self.config_path.parent / file_path).resolve()

        if not file_path.exists():
            raise ValueError(f"Graph file not found: {file_path}")

        # Dynamic import of graph module
        spec = importlib.util.spec_from_file_location(_module_name_for(graph_id), str(file_path.resolve()))
        if spec is None or spec.loader is None:
            raise ValueError(f"Failed to load graph module: {file_path}")

        module = importlib.util.module_from_spec(spec)
        module_name = spec.name
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise

        # Get the exported graph
        export_name = graph_info["export_name"]
        if not hasattr(module, export_name):
            raise ValueError(f"Graph export not found: {export_name} in {file_path}")

        graph = getattr(module, export_name)

        if callable(graph):
            # Classify the factory signature (populates the dispatch hook registry)
            classify_factory(graph, graph_id)

            if not is_factory(graph_id):
                # 0-arg factory — call once at load time
                if asyncio.iscoroutinefunction(graph):
                    graph = await graph()
                else:
                    graph = graph()
                # Handle async context managers / coroutines returned by 0-arg factories
                async with generate_graph(graph, graph_id) as resolved:
                    graph = resolved
            else:
                # Config/runtime factory — store the callable for per-request
                # invocation.  Do NOT call with defaults here; the factory will
                # be invoked with the real user/config on each request.  If a
                # base graph is needed later for schema extraction, _get_base_graph
                # will call _call_factory_with_defaults lazily.
                self._graph_factories[graph_id] = graph
                return None

        return graph

    async def _call_factory_with_defaults(self, fn: Callable, graph_id: str) -> Pregel | StateGraph:
        """Call a factory with minimal args to get a base graph for schema extraction.

        Intended **only** for introspection (schema extraction, graph
        structure discovery) — never for the hot execution path. Uses
        ``assistants.read`` access context and ``user=None``.

        .. note::

            ``build_server_runtime(user=None)`` may fall back to
            ``get_auth_ctx()`` if called within an HTTP request context,
            so the runtime may carry a real user. This is incidental,
            not guaranteed — callers must not rely on it.

        Args:
            fn: The factory callable.
            graph_id: The graph identifier.

        Returns:
            A compiled ``Pregel`` or uncompiled ``StateGraph``.
        """
        empty_config: dict[str, Any] = {"configurable": {}}
        runtime = build_server_runtime(
            access_context="assistants.read",
            store=None,
            user=None,
        )
        result = invoke_factory(fn, graph_id, empty_config, runtime)

        # Resolve async context managers, coroutines, etc.
        async with generate_graph(result, graph_id) as resolved:
            graph = resolved
        return graph

    def list_graphs(self) -> dict[str, str]:
        """List all available graphs."""
        return {graph_id: info["file_path"] for graph_id, info in self._graph_registry.items()}

    def invalidate_cache(self, graph_id: str | None = None) -> None:
        """Invalidate graph cache for hot-reload.

        Clears both the base graph cache and the factory callable registry,
        as well as the factory dispatch hooks in the ``graph_factory`` module.
        The module is also removed from ``sys.modules`` so the next import
        re-executes the file.

        After invalidation, ``_graph_factories`` is empty. The next call to
        ``_get_base_graph`` will fall through to ``_load_graph_from_file``,
        which re-discovers and re-classifies the factory, then retries via
        the factory path — so callers do not need to re-run
        ``_load_all_graph_modules`` after invalidation.

        Args:
            graph_id: Specific graph to invalidate, or ``None`` to clear all.
        """
        if graph_id:
            self._base_graph_cache.pop(graph_id, None)
            self._graph_factories.pop(graph_id, None)
            sys.modules.pop(_module_name_for(graph_id), None)
        else:
            self._base_graph_cache.clear()
            self._graph_factories.clear()
            for key in list(sys.modules.keys()):
                if key.startswith("aegra_graphs."):
                    sys.modules.pop(key, None)
        clear_factory_registry(graph_id)

    def get_config(self) -> dict[str, Any] | None:
        """Get loaded configuration"""
        return self.config

    def get_dependencies(self) -> list:
        """Get dependencies from config"""
        if self.config is None:
            return []
        return self.config.get("dependencies", [])

    def get_http_config(self) -> dict[str, Any] | None:
        """Get HTTP configuration from loaded config file.

        Returns:
            HTTP configuration dict or None if not configured
        """
        if self.config is None:
            return None
        return self.config.get("http")


# Global service instance
_langgraph_service = None


def get_langgraph_service() -> LangGraphService:
    """Get global LangGraph service instance"""
    global _langgraph_service
    if _langgraph_service is None:
        _langgraph_service = LangGraphService()
    return _langgraph_service


def inject_user_context(user: User | BaseUser | None, base_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Set the caller's `langgraph_auth_*` keys, and `user_id`/`user_display_name` unless already set.

    Whether a client may set the shorthand keys is decided before this, in `sanitize_client_config`.
    """
    config: dict[str, Any] = (base_config or {}).copy()
    configurable = {k: v for k, v in config.get("configurable", {}).items() if k not in AUTH_USER_CONFIG_KEYS}
    if user:
        configurable.update(
            langgraph_auth_user=user,
            langgraph_auth_user_id=user.identity,
            langgraph_auth_permissions=getattr(user, "permissions", None) or [],
        )
        configurable.setdefault("user_id", user.identity)
        configurable.setdefault("user_display_name", getattr(user, "display_name", None) or user.identity)
    config["configurable"] = configurable
    return config


def _server_owned_config_keys() -> frozenset[str]:
    if auth_module_configured():
        return SERVER_OWNED_CONFIG_KEYS | USER_SHORTHAND_KEYS
    return SERVER_OWNED_CONFIG_KEYS


def create_thread_config(thread_id: str, user: User | BaseUser | None) -> dict[str, Any]:
    config = inject_user_context(user, {})
    config["configurable"]["thread_id"] = thread_id
    return config


def create_run_config(
    run_id: str,
    thread_id: str,
    user: User | BaseUser | None,
    *,
    assistant_id: str | None,
    graph_id: str,
    additional_config: dict[str, Any] | None = None,
    checkpoint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create the LangGraph config for a run: the client config, then server-owned keys over it."""
    client_config = sanitize_client_config(additional_config, server_owned=_server_owned_config_keys())
    cfg = inject_user_context(user, client_config)
    cfg["configurable"].update(checkpoint_coordinates(checkpoint))
    cfg["configurable"].update(thread_id=thread_id, run_id=run_id, assistant_id=assistant_id, graph_id=graph_id)
    # astream_events names its root run after the root run_id.
    cfg["run_id"] = run_id

    tracing_callbacks = get_tracing_callbacks()
    if tracing_callbacks:
        cfg["callbacks"] = tracing_callbacks

    cfg.setdefault("metadata", {})
    user_identity = user.identity if user else None
    cfg["metadata"].update(get_tracing_metadata(run_id, thread_id, user_identity))
    return cfg
