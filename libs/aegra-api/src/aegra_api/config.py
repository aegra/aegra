"""Configuration management for Aegra settings (HTTP, auth, store)"""

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict

import structlog

from aegra_api.settings import settings

logger = structlog.get_logger(__name__)


class CorsConfig(TypedDict, total=False):
    """CORS configuration options"""

    allow_origins: list[str]
    allow_origin_regex: str
    allow_methods: list[str]
    allow_headers: list[str]
    allow_credentials: bool
    expose_headers: list[str]
    max_age: int


class HttpConfig(TypedDict, total=False):
    """HTTP configuration options for custom routes and protocol adapters"""

    app: str
    """Import path for custom Starlette/FastAPI app to mount"""
    enable_custom_route_auth: bool
    """Apply Aegra authentication dependency to custom routes (uses FastAPI dependencies, not middleware)"""
    cors: CorsConfig | None
    """Custom CORS configuration"""
    disable_webhooks: bool
    """Stop run-completion webhook calls; requests that set a webhook get a 422"""
    disable_mcp: bool
    """True disables /mcp, False requires a compatible MCP SDK. Omitted: enabled when the SDK is installed."""


class WebhookUrlPolicyConfig(TypedDict, total=False):
    """Which user-supplied webhook URLs the server agrees to call."""

    require_https: bool
    allowed_domains: list[str]
    allowed_ports: list[int]
    max_url_length: int
    disable_loopback: bool
    disable_private_ips: bool


class WebhooksConfig(TypedDict, total=False):
    """Run-completion webhook settings, same shape as LangGraph's ``webhooks`` block."""

    env_prefix: str
    """Required prefix for env vars referenced from header templates (default LG_WEBHOOK_)"""
    url: WebhookUrlPolicyConfig
    """URL policy applied when a webhook is accepted and again before each call"""
    headers: dict[str, str]
    """Static headers sent with every call; values may contain ${{ env.VAR }} templates"""
    allowed_fields: list[str]
    """Top-level payload keys to send; all keys when unset"""


class StoreIndexConfig(TypedDict, total=False):
    """Configuration for vector embeddings in store.

    Enables semantic similarity search using pgvector.
    See: https://github.com/aegra/aegra/issues/104
    """

    dims: int
    """Embedding vector dimensions (e.g., 1536 for OpenAI text-embedding-3-small)"""
    embed: str
    """Embedding model as '<provider>:<model-id>', or a custom one as 'path/to/file.py:name'
    Examples:
    - openai:text-embedding-3-small (1536 dims)
    - openai:text-embedding-3-large (3072 dims)
    - bedrock:amazon.titan-embed-text-v2:0 (1024 dims)
    - cohere:embed-english-v3.0 (1024 dims)
    - ./embeddings.py:embed (an embedding function or Embeddings instance, path relative to the config file)
    """
    embed_kwargs: dict[str, Any]
    """Keyword arguments for the provider's embeddings class, passed to init_embeddings with a provider string.
    Example: {"dimensions": 512} with openai:text-embedding-3-small
    """
    fields: list[str] | None
    """JSON fields to embed. Defaults to ["$"] (entire document).
    Examples:
    - ["$"] - Embed entire document as one unit
    - ["text", "summary"] - Embed specific top-level fields
    - ["metadata.title", "content.text"] - JSON path notation
    """


class StoreConfig(TypedDict, total=False):
    """Store configuration options"""

    index: StoreIndexConfig | None
    """Vector index configuration for semantic search"""
    scopes: dict[str, list[str]]
    """Map of namespace prefix -> list of User attributes used for configurable store scoping."""


class CheckpointerTTLConfig(TypedDict, total=False):
    """Thread TTL configuration nested under the checkpointer section."""

    strategy: str
    """Expiry strategy: 'delete' (thread + checkpoints) or 'keep_latest' (prune history)."""
    default_ttl: float
    """Default thread TTL in minutes applied to newly created threads."""
    sweep_interval_minutes: float
    """How often the background sweep runs."""
    sweep_limit: int
    """Max threads processed per sweep iteration."""


class CheckpointerConfig(TypedDict, total=False):
    """Checkpointer configuration options."""

    ttl: CheckpointerTTLConfig | None
    """Thread TTL / retention policy."""
    durability: str
    """Default checkpoint durability for runs that do not set one: 'sync', 'async' or 'exit'."""


class AuthConfig(TypedDict, total=False):
    """Auth configuration options."""

    path: str
    """Import path for auth handler in format './file.py:variable' or 'module:variable'.
    Examples:
    - './auth.py:auth' - Load 'auth' from auth.py in project root
    - './src/auth/firebase.py:auth' - Load from nested path
    - 'mypackage.auth:auth' - Load from installed package
    """
    disable_studio_auth: bool
    """Disable authentication for LangGraph Studio connections"""


# LangGraph accepts these in `auth`; Aegra does not implement them, and neither affects who gets in.
_UNSUPPORTED_AUTH_KEYS = frozenset({"openapi", "cache"})
DEFAULT_CONFIG_NAME = "aegra.json"


class ConfigError(ValueError):
    """The config names a file or an auth setting that cannot be used as written."""


def _resolve_config_path() -> Path | None:
    """Resolve config file path using standard resolution order.

    Resolution order:
    1) AEGRA_CONFIG env var (must exist unless it is the default name)
    2) aegra.json in CWD
    3) langgraph.json in CWD (fallback for compatibility)

    Returns:
        Path to config file or None if not found
    """
    if env_path := settings.app.AEGRA_CONFIG:
        path = Path(env_path)
        if path.exists():
            return path
        # A named config that is gone must not be swapped for whatever else is in CWD:
        # that file may have no auth. Only the default name keeps the langgraph.json fallback.
        if env_path != DEFAULT_CONFIG_NAME:
            raise ConfigError(f"AEGRA_CONFIG={env_path!r} not found")
        logger.warning(f"AEGRA_CONFIG={env_path!r} not found, falling back to config discovery")

    # 2) aegra.json if present
    aegra_path = Path("aegra.json")
    if aegra_path.exists():
        return aegra_path

    # 3) fallback to langgraph.json
    langgraph_path = Path("langgraph.json")
    if langgraph_path.exists():
        return langgraph_path

    return None


def load_config() -> dict[str, Any] | None:
    """Load full config file using standard resolution order.

    Returns:
        Full config dict or None if not found
    """
    config_path = _resolve_config_path()
    if not config_path:
        return None

    try:
        with config_path.open() as f:
            data = json.load(f)
        if not isinstance(data, dict):
            logger.warning(f"Config file {config_path} does not contain a JSON object")
            return None
        return data
    except Exception as e:
        logger.warning(f"Failed to load config from {config_path}: {e}")
        return None


def load_http_config() -> HttpConfig | None:
    """Load HTTP config from aegra.json or langgraph.json.

    Uses standard config resolution order.

    Returns:
        HTTP configuration dict or None if not found
    """
    config = load_config()
    if config is None:
        return None

    http_config = config.get("http")
    if http_config:
        config_path = _resolve_config_path()
        logger.info(f"Loaded HTTP config from {config_path}")
        return http_config

    return None


def load_store_config() -> StoreConfig | None:
    """Load store config from aegra.json or langgraph.json.

    Uses standard config resolution order.

    Returns:
        Store configuration dict or None if not found
    """
    config = load_config()
    if config is None:
        return None

    store_config = config.get("store")
    if store_config:
        config_path = _resolve_config_path()
        logger.info(f"Loaded store config from {config_path}")
        return store_config

    return None


def load_checkpointer_config() -> CheckpointerConfig | None:
    """Load checkpointer config from aegra.json or langgraph.json.

    Uses standard config resolution order.

    Returns:
        Checkpointer configuration dict or None if not found
    """
    config = load_config()
    if config is None:
        return None

    checkpointer_config = config.get("checkpointer")
    if checkpointer_config:
        config_path = _resolve_config_path()
        logger.info(f"Loaded checkpointer config from {config_path}")
        return checkpointer_config

    return None


def load_webhooks_config() -> WebhooksConfig | None:
    """Load webhooks config from aegra.json or langgraph.json.

    Uses standard config resolution order.

    Returns:
        Webhooks configuration dict or None if not found
    """
    config = load_config()
    if config is None:
        return None

    webhooks_config = config.get("webhooks")
    if webhooks_config:
        config_path = _resolve_config_path()
        logger.info(f"Loaded webhooks config from {config_path}")
        return webhooks_config

    return None


def load_auth_config() -> AuthConfig | None:
    """Load auth config from aegra.json or langgraph.json.

    Uses standard config resolution order.

    Returns:
        Auth configuration dict or None if not found

    Raises:
        ConfigError: ``auth`` is set but malformed. Reading it as "no auth" would serve every caller as anonymous.
    """
    config = load_config()
    if config is None:
        return None

    auth_config = config.get("auth")
    if auth_config is None or auth_config == {}:
        return None
    if not isinstance(auth_config, dict):
        raise ConfigError(
            f'\'auth\' must be an object such as {{"path": "./auth.py:auth"}}, not {type(auth_config).__name__}'
        )
    unknown = set(auth_config) - set(AuthConfig.__annotations__) - _UNSUPPORTED_AUTH_KEYS
    if unknown:
        raise ConfigError(
            f"Unknown key(s) in 'auth': {sorted(unknown)}. Supported: {sorted(AuthConfig.__annotations__)}"
        )
    if "path" in auth_config and not isinstance(auth_config["path"], str):
        raise ConfigError("'auth.path' must be a string such as './auth.py:auth'")
    if ignored := sorted(_UNSUPPORTED_AUTH_KEYS & set(auth_config)):
        logger.warning(f"auth keys {ignored} are not supported by Aegra and have no effect")

    logger.info(f"Loaded auth config from {_resolve_config_path()}")
    return auth_config


def get_extensions() -> dict[str, Any]:
    """Return the application-owned `extensions` section of the resolved config file.

    Aegra never reads or validates this section; it exists for the application's own settings.
    """
    config = load_config()
    if config is None:
        return {}

    if "extensions" not in config:
        return {}
    extensions = config["extensions"]
    if not isinstance(extensions, dict):
        logger.warning(f"'extensions' in {_resolve_config_path()} is not a JSON object, ignoring it")
        return {}
    return extensions


def get_config_dir() -> Path | None:
    """Get the directory containing the config file.

    This is used to resolve relative paths in the config file
    (graphs, http.app, auth.path) relative to the config location.

    Returns:
        Path to config directory or None if no config found
    """
    config_path = _resolve_config_path()
    if config_path and config_path.exists():
        return config_path.parent.resolve()
    return None


def setup_dependencies() -> None:
    """Add the config file's ``dependencies`` to ``sys.path`` (see ``add_dependency_paths``)."""
    config = load_config()
    config_dir = get_config_dir()
    if config is None or config_dir is None:
        return
    add_dependency_paths(config.get("dependencies", []), config_dir=config_dir)


def add_dependency_paths(dependencies: Sequence[str] | None, *, config_dir: Path) -> None:
    """Add dependency directories to ``sys.path``, the first one with the highest priority.

    Relative paths are resolved against ``config_dir``. A missing directory is logged and skipped,
    and an empty or null ``dependencies`` adds nothing.
    """
    if not dependencies:
        return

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
