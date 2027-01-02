"""FastAPI application for Aegra (Agent Protocol Server)"""

import re
from collections.abc import AsyncIterator, Iterator
from contextlib import AsyncExitStack, asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import structlog
from asgi_correlation_id import CorrelationIdMiddleware
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.dependencies.utils import get_parameterless_sub_dependant
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute, APIRouter
from packaging.specifiers import SpecifierSet
from starlette.requests import HTTPConnection
from starlette.routing import compile_path

from aegra_api import __version__
from aegra_api.api.assistants import router as assistants_router
from aegra_api.api.crons import router as crons_router
from aegra_api.api.event_streaming import router as event_streaming_router
from aegra_api.api.runs import router as runs_router
from aegra_api.api.stateless_runs import router as stateless_runs_router
from aegra_api.api.store import router as store_router
from aegra_api.api.threads import router as threads_router
from aegra_api.config import ConfigError, CorsConfig, HttpConfig, get_config_dir, load_http_config
from aegra_api.core.app_loader import load_custom_app
from aegra_api.core.auth_deps import require_auth
from aegra_api.core.auth_enforcement import apply_auth_enforcement
from aegra_api.core.auth_middleware import get_auth_backend
from aegra_api.core.database import db_manager
from aegra_api.core.health import router as health_router
from aegra_api.core.migrations import run_migrations_async
from aegra_api.core.redis_manager import redis_manager
from aegra_api.core.route_merger import (
    mcp_lifespan,
    merge_exception_handlers,
    merge_lifespans,
)
from aegra_api.middleware import ContentTypeFixMiddleware, StructLogMiddleware
from aegra_api.models.errors import AgentProtocolError, get_error_type
from aegra_api.observability.metrics import setup_prometheus_metrics
from aegra_api.observability.setup import setup_observability
from aegra_api.services.broker import broker_manager
from aegra_api.services.cron_scheduler import cron_scheduler
from aegra_api.services.executor import executor
from aegra_api.services.langgraph_service import get_langgraph_service
from aegra_api.services.lease_reaper import lease_reaper
from aegra_api.services.run_cleanup import cleanup_tasks_for_shutdown
from aegra_api.services.run_preparation import get_default_durability
from aegra_api.services.thread_hooks import load_thread_deleted_hook, thread_hook_dispatcher
from aegra_api.services.thread_ttl import get_thread_ttl_config, thread_ttl_sweeper
from aegra_api.services.webhook_delivery import webhook_dispatcher
from aegra_api.services.webhook_policy import get_webhook_settings
from aegra_api.settings import settings
from aegra_api.utils.setup_logging import setup_logging

OPENAPI_TAGS: list[dict[str, Any]] = [
    {"name": "Assistants", "description": "A configured instance of a graph."},
    {"name": "Threads", "description": "Accumulated state and outputs from a group of runs."},
    {"name": "Thread Runs", "description": "Invoke a graph on a thread, updating its persistent state."},
    {"name": "Stateless Runs", "description": "Invoke a graph without state or memory persistence."},
    {"name": "Crons", "description": "Scheduled recurring runs on a cron schedule."},
    {"name": "Store", "description": "Persistent key-value and semantic storage available from any thread."},
    {"name": "Event Streaming", "description": "Agent Protocol v2 thread event streaming and commands."},
    {"name": "Health", "description": "Server health checks and service information."},
]

setup_logging()
logger = structlog.getLogger(__name__)
_MCP_INSTALL_HINT = "Install aegra-api[mcp] or aegra-cli[mcp] to enable /mcp."

# Default CORS headers required for LangGraph SDK stream reconnection
DEFAULT_EXPOSE_HEADERS = ["Content-Location", "Location"]


def _log_connection_help(error: Exception) -> None:
    """Log a helpful error message when database connection fails."""
    logger.error(
        "Could not connect to PostgreSQL",
        error=str(error),
        hint="Check your database configuration and ensure PostgreSQL is running.",
    )
    logger.error(
        "Troubleshooting tips:\n"
        "  - Local development?  Run 'aegra dev' (starts PostgreSQL automatically)\n"
        "  - Docker deployment?  Run 'aegra up' (starts PostgreSQL + app)\n"
        "  - External database?  Check DATABASE_URL or POSTGRES_* vars in your .env\n"
        "  - Missing .env file?  Copy .env.example to .env and configure it"
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """FastAPI lifespan context manager for startup/shutdown"""
    # Resolve the durability default up front: an invalid value fails the boot, not every run.
    get_default_durability()
    # Same for webhooks: a bad URL policy or an unset header variable fails the boot.
    get_webhook_settings()
    # A configured auth.path that cannot load must stop the boot; it never falls back to anonymous.
    get_auth_backend()

    # Multi-pod K8s: set RUN_MIGRATIONS_ON_STARTUP=false + run `aegra db upgrade`
    # out-of-band. See docs/guides/deployment.mdx.
    if settings.app.RUN_MIGRATIONS_ON_STARTUP:
        try:
            await run_migrations_async()
        except (ConnectionRefusedError, OSError) as e:
            _log_connection_help(e)
            raise
    else:
        logger.info("skipping startup migrations (RUN_MIGRATIONS_ON_STARTUP=false)")

    # Startup: Initialize database and LangGraph components
    try:
        await db_manager.initialize()
    except (ConnectionRefusedError, OSError) as e:
        _log_connection_help(e)
        raise

    # Each cleanup is registered once its step has started; they run in reverse start order
    # on shutdown (ttl sweeper → cron → reaper → executor drains jobs → thread-deleted hooks → webhooks
    # → broker → Redis → DB).
    async with AsyncExitStack() as stack:
        stack.push_async_callback(db_manager.close)

        # Observability
        setup_observability()

        # Initialize LangGraph service
        langgraph_service = get_langgraph_service()
        await langgraph_service.initialize()

        # Initialize Redis broker (if enabled)
        if settings.redis.REDIS_BROKER_ENABLED:
            try:
                await redis_manager.initialize()
            except (ConnectionError, OSError) as e:
                logger.error(
                    "Cannot connect to Redis. "
                    "Set REDIS_BROKER_ENABLED=false for single-instance mode without Redis, "
                    "or ensure Redis is running at REDIS_URL.",
                    redis_url=settings.redis.redacted_url,
                    error=str(e),
                )
                raise
            stack.push_async_callback(redis_manager.close)
        else:
            logger.warning(
                "Running without Redis broker. Background runs have no crash recovery "
                "or horizontal scaling. Set REDIS_BROKER_ENABLED=true and configure "
                "REDIS_URL for production use.",
            )

        # Start broker manager (cleanup task for in-memory, cancel listener for Redis)
        await broker_manager.start()
        stack.push_async_callback(broker_manager.stop)

        # Registered before the executor so it drains after it: runs finalized while draining queue webhooks.
        stack.push_async_callback(webhook_dispatcher.stop)
        # Loaded after the graphs so a module path under `dependencies` resolves; a bad path stops the boot.
        # Its stop also waits for stateless cleanup whose run has ended, so the threads it deletes reach the hook.
        thread_hook_dispatcher.configure(load_thread_deleted_hook(), pending_deletes=cleanup_tasks_for_shutdown)
        stack.push_async_callback(thread_hook_dispatcher.stop)

        # Start executor (spawns worker coroutines when Redis is enabled)
        await executor.start()
        stack.push_async_callback(executor.stop)

        # Start lease reaper (recovers crashed worker runs, Redis mode only)
        if settings.redis.REDIS_BROKER_ENABLED:
            await lease_reaper.start()
            stack.push_async_callback(lease_reaper.stop)

        # Start cron scheduler (fires due cron jobs)
        if settings.cron.CRON_ENABLED:
            await cron_scheduler.start()
            stack.push_async_callback(cron_scheduler.stop)

        # Start thread TTL sweeper (deletes/compacts expired threads); resolving
        # the config here also fails fast on an invalid retention policy.
        if get_thread_ttl_config() is not None:
            await thread_ttl_sweeper.start()
            stack.push_async_callback(thread_ttl_sweeper.stop)

        await stack.enter_async_context(mcp_lifespan(app))
        yield


# Define core exception handlers
async def agent_protocol_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    """Convert HTTP exceptions to Agent Protocol error format"""
    return JSONResponse(
        status_code=exc.status_code,
        content=AgentProtocolError(
            error=get_error_type(exc.status_code),
            message=exc.detail,
            details=getattr(exc, "details", None),
        ).model_dump(),
    )


async def general_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Handle unexpected exceptions"""
    return JSONResponse(
        status_code=500,
        content=AgentProtocolError(
            error="internal_error",
            message="An unexpected error occurred",
            details=None,  # FIX: do not leak internal exception details
        ).model_dump(),
    )


exception_handlers = {
    HTTPException: agent_protocol_exception_handler,
    Exception: general_exception_handler,
}


# Define root endpoint handler
async def root_handler() -> dict[str, str]:
    """Root endpoint"""
    return {
        "message": settings.app.PROJECT_NAME,
        "version": __version__,
        "status": "running",
    }


async def _require_auth_on_http(connection: HTTPConnection) -> None:
    """``require_auth`` for custom routes; websocket routes under an included router pass through."""
    # An included router's dependencies reach its websockets too, and a Request-typed
    # dependency there fails every connection with a TypeError.
    if isinstance(connection, Request):
        await require_auth(connection)


CUSTOM_ROUTE_AUTH = [Depends(_require_auth_on_http)]


def _apply_auth_to_custom_routes(app: FastAPI, auth_deps: list[Any]) -> int:
    """Prepend ``auth_deps`` to every FastAPI route the custom app declares.

    Must run before the core routers are included: health checks and the root
    stay public, and protocol routes carry their own auth. Returns the number
    of routes protected.
    """
    fastapi_pages = {app.openapi_url, app.docs_url, app.redoc_url, app.swagger_ui_oauth2_redirect_url}
    protected = 0
    uncovered: list[str] = []

    def walk(routes: list[Any], context_changed: bool | None) -> None:
        """``context_changed`` is None outside an included router, else whether its context got ``auth_deps``."""
        nonlocal protected
        for route in routes:
            if isinstance(route, APIRoute):
                if context_changed is None:
                    protected += _prepend_dependencies(route, auth_deps)
                else:
                    protected += int(context_changed)
                continue
            # FastAPI wraps included routers; newer versions expose the wrapped
            # router as `original_router` rather than `routes`.
            nested = getattr(route, "original_router", None)
            if nested is not None:
                changed = _prepend_to_include_context(route, auth_deps) if context_changed is None else context_changed
                walk(list(nested.routes), changed)
                # Effective routes are cached until the wrapped router reports a change; a
                # schema built at import would otherwise keep serving them unauthenticated.
                getattr(nested, "_mark_routes_changed", lambda: None)()
            elif getattr(route, "routes", None):
                # A mounted app's routes never inherit an include context.
                walk(list(route.routes), None)
            elif getattr(route, "path", None) not in fastapi_pages:
                uncovered.append(getattr(route, "path", repr(route)))

    walk(list(app.routes), None)
    logger.info("Applied authentication dependency to custom routes", route_count=protected)
    if uncovered:
        # Plain Starlette routes and mounted non-FastAPI apps take no dependency, and
        # websockets are skipped by `_require_auth_on_http`; say so rather than imply cover.
        logger.warning("enable_custom_route_auth does not cover these custom routes", paths=uncovered)
    return protected


def _prepend_to_include_context(included: Any, deps: list[Any]) -> bool:
    """Put ``deps`` ahead of an included router's app- and include-level dependencies, once."""
    # On FastAPI >= 0.137 those run before every route's own list, so prepending
    # to the route alone would let them execute for unauthenticated requests.
    context = included.include_context
    if any(dep in context.dependencies for dep in deps):
        return False
    context.dependencies = [*deps, *context.dependencies]
    return True


def _prepend_dependencies(route: APIRoute, deps: list[Any]) -> int:
    """Prepend ``deps`` to one route, once. Returns 1 if the route changed."""
    if any(dep in route.dependencies for dep in deps):
        return 0
    route.dependencies = [*deps, *route.dependencies]
    # `dependencies` alone is only read at construction time; mirror what
    # APIRoute.__init__ does so the already-built dependant picks it up.
    for dep in reversed(deps):
        route.dependant.dependencies.insert(0, get_parameterless_sub_dependant(depends=dep, path=route.path_format))
    return 1


def _add_cors_middleware(app: FastAPI, cors_config: CorsConfig | None) -> None:
    """Add CORS middleware with config or defaults.

    When ``allow_origin_regex`` is configured, ``allow_origins`` defaults to an
    empty list so the regex is useful, and ``allow_credentials`` defaults to
    ``False``. Without a regex, existing origin and credential defaults apply.

    Args:
        app: FastAPI application instance
        cors_config: CORS configuration dict or None for defaults
    """
    if cors_config:
        allow_origin_regex = cors_config.get("allow_origin_regex")
        has_origin_regex = allow_origin_regex is not None
        origins = cors_config.get("allow_origins", [] if has_origin_regex else ["*"])
        credentials = cors_config.get(
            "allow_credentials",
            False if has_origin_regex else origins not in (["*"], "*"),
        )
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_origin_regex=allow_origin_regex,
            allow_credentials=credentials,
            allow_methods=cors_config.get("allow_methods", ["*"]),
            allow_headers=cors_config.get("allow_headers", ["*"]),
            expose_headers=cors_config.get("expose_headers", DEFAULT_EXPOSE_HEADERS),
            max_age=cors_config.get("max_age", 600),
        )
    else:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=DEFAULT_EXPOSE_HEADERS,
        )


def _add_common_middleware(app: FastAPI, cors_config: CorsConfig | None) -> None:
    """Add common middleware stack in correct order.

    Middleware runs in reverse registration order, so we register:
    1. ContentTypeFixMiddleware (outermost - fixes text/plain → application/json)
    2. CORSMiddleware (handles preflight early)
    3. CorrelationIdMiddleware (adds request ID)
    4. StructLogMiddleware (innermost - logs with correlation ID)

    Args:
        app: FastAPI application instance
        cors_config: CORS configuration dict or None for defaults
    """
    app.add_middleware(StructLogMiddleware)
    app.add_middleware(CorrelationIdMiddleware)
    _add_cors_middleware(app, cors_config)
    app.add_middleware(ContentTypeFixMiddleware)


def _api_routes(routes: list[Any], prefix: str = "") -> Iterator[tuple[str, APIRoute]]:
    """Every ``APIRoute`` with the path it is served at, walking included routers.

    FastAPI wraps an included router rather than flattening it, and its routes carry their unprefixed path.
    """
    for route in routes:
        if isinstance(route, APIRoute):
            yield prefix + route.path, route
            continue
        nested = getattr(route, "original_router", None)
        if nested is not None:
            context = getattr(route, "include_context", None)
            yield from _api_routes(list(nested.routes), prefix + getattr(context, "prefix", ""))
        # A Mount or Host is a separate app that this schema does not document,
        # so it cannot stand in for a core operation.


_GROUP_NAME = re.compile(r"\(\?P<[^>]+>")


def _url_space(path: str) -> str:
    """The requests *path* matches, so ``{id}`` and ``{id:str}`` compare equal and ``{p:path}`` does not."""
    pattern, _, _ = compile_path(path)
    return _GROUP_NAME.sub("(", pattern.pattern)


def _claimed_operations(app: FastAPI) -> set[tuple[str, str]]:
    """The ``(path, method)`` pairs the app already serves, by URL space."""
    return {
        (_url_space(path), method) for path, route in _api_routes(list(app.routes)) for method in route.methods or set()
    }


def _include_core_router(app: FastAPI, router: APIRouter, claimed: set[tuple[str, str]]) -> None:
    """Include *router*, leaving out operations the app already declares.

    The custom route already wins dispatch; dropping the core duplicate makes the schema agree.
    """
    overridden = [route for route in router.routes if isinstance(route, APIRoute) and _overrides(route, claimed)]
    if not overridden:
        app.include_router(router)
        return

    for route in overridden:
        logger.warning(
            "Custom app overrides core route",
            path=route.path,
            methods=sorted(route.methods or set()),
        )

    kept = APIRouter()
    kept.routes = [route for route in router.routes if route not in overridden]
    app.include_router(kept)


def _overrides(route: APIRoute, claimed: set[tuple[str, str]]) -> bool:
    """Whether the app has taken over every method of *route*.

    A partial claim keeps the route whole: losing an unclaimed method is worse than a duplicate.
    """
    methods = route.methods or set()
    space = _url_space(route.path)
    claimed_methods = {method for method in methods if (space, method) in claimed}
    if not claimed_methods:
        return False
    if claimed_methods < methods:
        logger.warning(
            "Custom app claims only some methods of a core route; keeping it whole",
            path=route.path,
            claimed=sorted(claimed_methods),
            declared=sorted(methods),
        )
        return False
    return True


def _include_core_routers(app: FastAPI) -> None:
    """Include all core API routers with auth dependency.

    Routers are included in consistent order:
    1. Health (no auth)
    2. Assistants (with auth)
    3. Threads (with auth)
    4. Runs (with auth)
    5. Stateless Runs (with auth)
    6. Crons (with auth)
    7. Store (with auth)

    Args:
        app: FastAPI application instance
    """
    claimed = _claimed_operations(app)
    for router in (
        health_router,
        assistants_router,
        threads_router,
        runs_router,
        stateless_runs_router,
        crons_router,
        store_router,
        event_streaming_router,
    ):
        _include_core_router(app, router, claimed)

    # Attach @auth.on dispatch from the route registry. Routes must opt out
    # explicitly; forgetting the in-body call no longer disables authorization.
    # Keyed by the literal path, so an override spelled differently from the
    # core route it replaced (`{id}` for `{thread_id}`) gets no enforcer.
    apply_auth_enforcement(app)


def _mcp_enabled(http_config: HttpConfig | None) -> bool:
    """Honor explicit configuration and auto-detect the optional SDK otherwise."""
    disabled = (http_config or {}).get("disable_mcp")
    if disabled:
        return False
    try:
        sdk_version = version("mcp")
    except PackageNotFoundError:
        sdk_version = None
    if sdk_version and sdk_version in SpecifierSet(">=1.30,<2"):
        return True

    if disabled is False:
        raise ConfigError(_MCP_INSTALL_HINT)
    logger.warning(
        "MCP endpoint /mcp is not being served: no compatible MCP SDK is installed. "
        + _MCP_INSTALL_HINT
        + " Set http.disable_mcp to true to silence this warning."
    )
    return False


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        Configured FastAPI application instance
    """
    http_config: HttpConfig | None = load_http_config()
    cors_config: CorsConfig | None = http_config.get("cors") if http_config else None

    # Try to load custom app if configured
    user_app = None
    if http_config and http_config.get("app"):
        try:
            config_dir = get_config_dir()
            user_app = load_custom_app(http_config["app"], base_dir=config_dir)
            logger.info("Custom app loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load custom app: {e}", exc_info=True)
            raise

    if user_app:
        if not isinstance(user_app, FastAPI):
            raise TypeError(
                "Custom apps must be FastAPI applications. Use: from fastapi import FastAPI; app = FastAPI()"
            )

        application = user_app
        if http_config and http_config.get("enable_custom_route_auth", False):
            _apply_auth_to_custom_routes(application, CUSTOM_ROUTE_AUTH)
        if not application.openapi_tags:
            application.openapi_tags = OPENAPI_TAGS
        _include_core_routers(application)

        # Add root endpoint if not already defined
        if not any(route.path == "/" for route in application.routes if hasattr(route, "path")):
            application.get("/")(root_handler)

        application = merge_lifespans(application, lifespan)
        application = merge_exception_handlers(application, exception_handlers)
        _add_common_middleware(application, cors_config)
    else:
        application = FastAPI(
            title=settings.app.PROJECT_NAME,
            description="Production-ready Agent Protocol server",
            version=settings.app.VERSION,
            debug=settings.app.DEBUG,
            docs_url="/docs",
            redoc_url="/redoc",
            lifespan=lifespan,
            openapi_tags=OPENAPI_TAGS,
        )

        _add_common_middleware(application, cors_config)
        _include_core_routers(application)

        for exc_type, handler in exception_handlers.items():
            application.exception_handler(exc_type)(handler)

        application.get("/")(root_handler)

    application.state.aegra_mcp_enabled = _mcp_enabled(http_config)
    if application.state.aegra_mcp_enabled:
        try:
            from aegra_api.adapters.mcp_adapter import mount_mcp
        except ImportError as exc:
            raise ConfigError(_MCP_INSTALL_HINT) from exc

        mount_mcp(application, cors_config=cors_config)

    setup_prometheus_metrics(application)

    return application


# Create application instance
app = create_app()


if __name__ == "__main__":
    import uvicorn

    port = int(settings.app.PORT)
    uvicorn.run(app, host=settings.app.HOST, port=port)  # nosec B104 - binding to all interfaces is intentional
