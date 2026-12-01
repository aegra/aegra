"""
Authentication middleware integration for Aegra.

This module integrates authentication system with FastAPI
using Starlette's AuthenticationMiddleware.
"""

import functools
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

import structlog
from langgraph_sdk import Auth
from langgraph_sdk.auth.types import MinimalUserDict
from starlette.authentication import (
    AuthCredentials,
    AuthenticationBackend,
    AuthenticationError,
    BaseUser,
)
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse

from aegra_api.config import get_config_dir, load_auth_config
from aegra_api.constants import SYSTEM_USER_ID
from aegra_api.models.errors import AgentProtocolError
from aegra_api.settings import settings

logger = structlog.getLogger(__name__)


_AUTH_TYPES = ("noop", "custom")


class AuthLoadError(RuntimeError):
    """``auth.path`` is set but cannot be loaded. Serving as anonymous would drop all access control."""


class LangGraphUser(BaseUser):
    """
    User wrapper that implements Starlette's BaseUser interface
    while preserving auth data.
    """

    def __init__(self, user_data: Auth.types.MinimalUserDict):
        self._user_data = user_data

    @property
    def identity(self) -> str:
        return self._user_data["identity"]

    @property
    def is_authenticated(self) -> bool:
        return self._user_data.get("is_authenticated", True)

    @property
    def display_name(self) -> str:
        return self._user_data.get("display_name", self.identity)

    def __getattr__(self, name: str) -> Any:
        """Allow access to any additional fields from auth data"""
        if name in self._user_data:
            return self._user_data[name]
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def to_dict(self) -> MinimalUserDict:
        """Return the underlying user data dict"""
        return self._user_data.copy()


class LangGraphAuthBackend(AuthenticationBackend):
    """
    Authentication backend that uses the auth system.

    This bridges @auth.authenticate handlers with
    Starlette's AuthenticationMiddleware.
    """

    def __init__(self) -> None:
        self.auth_instance = self._load_auth_instance()
        if self.auth_instance is None:
            logger.warning(
                "No auth file configured — all requests share a single 'anonymous' identity. "
                "Data is NOT isolated between users in this mode. "
                "Configure 'auth.path' in aegra.json before serving multiple users. "
                "See: https://docs.aegra.dev/guides/authentication"
            )

    def _load_auth_instance(self) -> Auth | None:
        """The Auth instance from ``auth.path``, or None when no path is configured."""
        auth_config = load_auth_config()
        if not auth_config or "path" not in auth_config:
            logger.debug("No auth path configured")
            return None
        auth_path = auth_config["path"]
        logger.info(f"Loading auth from config path: {auth_path}")
        return self._load_from_path(auth_path)

    def _load_from_path(self, path: str) -> Auth:
        """Load auth from './file.py:var' or 'module:var'. Relative paths resolve from the config directory."""
        if ":" not in path:
            raise AuthLoadError(f"Invalid auth path format (missing ':'): {path}")

        module_path, var_name = path.rsplit(":", 1)

        # Handle file path format: ./file.py or ./path/to/file.py or ../file.py
        is_file_path = module_path.endswith(".py") or module_path.startswith("./") or module_path.startswith("../")
        if is_file_path:
            file_path = Path(module_path)

            # Resolve relative paths from config directory
            if not file_path.is_absolute():
                config_dir = get_config_dir()
                if config_dir:
                    file_path = (config_dir / file_path).resolve()
                else:
                    # Fallback to CWD if no config found
                    file_path = (Path.cwd() / file_path).resolve()

            return self._load_from_file(file_path, var_name)

        # Handle module format: module.path
        return self._load_from_module(module_path, var_name)

    def _load_from_file(self, file_path: Path, var_name: str) -> Auth:
        if not file_path.exists():
            raise AuthLoadError(f"Auth file not found: {file_path}")

        if not file_path.is_file():
            raise AuthLoadError(f"Auth path is not a file: {file_path}")

        # Create a unique module name based on the file path
        module_name = f"auth_module_{file_path.stem}"

        spec = importlib.util.spec_from_file_location(module_name, str(file_path))
        if spec is None or spec.loader is None:
            raise AuthLoadError(f"Could not load auth module from {file_path}")

        auth_module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = auth_module
        # User code can raise anything at import time.
        try:
            spec.loader.exec_module(auth_module)
        except Exception as e:
            sys.modules.pop(module_name, None)
            raise AuthLoadError(f"Error loading auth from {file_path}: {e}") from e

        auth_instance = getattr(auth_module, var_name, None)
        if not isinstance(auth_instance, Auth):
            raise AuthLoadError(f"Variable '{var_name}' in {file_path} is not an Auth instance")

        logger.info(f"Successfully loaded auth instance from {file_path}:{var_name}")
        return auth_instance

    def _load_from_module(self, module_path: str, var_name: str) -> Auth:
        # User code can raise anything at import time, not only ImportError.
        try:
            module = importlib.import_module(module_path)
        except Exception as e:
            raise AuthLoadError(f"Error loading auth from module {module_path}: {e}") from e

        auth_instance = getattr(module, var_name, None)
        if not isinstance(auth_instance, Auth):
            raise AuthLoadError(f"Variable '{var_name}' in module {module_path} is not an Auth instance")

        logger.info(f"Successfully loaded auth instance from {module_path}:{var_name}")
        return auth_instance

    async def authenticate(self, conn: HTTPConnection) -> tuple[AuthCredentials, BaseUser] | None:
        """
        Authenticate request using the configured auth system.

        Args:
            conn: HTTP connection containing request headers

        Returns:
            Tuple of (credentials, user) if authenticated, None otherwise

        Raises:
            AuthenticationError: If authentication fails
        """
        # No auth module and AUTH_TYPE=noop: anonymous, so the server works out of the box.
        # AUTH_TYPE=custom without a module never gets here; get_auth_backend refuses it.
        if self.auth_instance is None:
            # The no-auth warning is emitted once at startup in __init__;
            # logging here would repeat it on every request.
            logger.debug("No auth file configured, defaulting to noop (anonymous) authentication")
            # Return anonymous user when no auth is configured.
            # WARNING: all callers share this identity; no tenant isolation is enforced.
            user_data: Auth.types.MinimalUserDict = {
                "identity": "anonymous",
                "display_name": "Anonymous User",
                "is_authenticated": False,
            }
            credentials = AuthCredentials([])
            user = LangGraphUser(user_data)
            return credentials, user

        if self.auth_instance._authenticate_handler is None:
            logger.warning("No authenticate handler configured, skipping authentication")
            return None

        try:
            # Convert headers to dict format expected by auth handlers
            headers = {
                key.decode() if isinstance(key, bytes) else key: value.decode() if isinstance(value, bytes) else value
                for key, value in conn.headers.items()
            }

            # Call the authenticate handler
            user_data = await self.auth_instance._authenticate_handler(headers)

            if not user_data or not isinstance(user_data, dict):
                raise AuthenticationError("Invalid user data returned from auth handler")

            if "identity" not in user_data:
                raise AuthenticationError("Auth handler must return 'identity' field")

            # Extract permissions for credentials
            permissions = user_data.get("permissions", [])
            if isinstance(permissions, str):
                permissions = [permissions]

            # Create Starlette-compatible user and credentials
            credentials = AuthCredentials(permissions)
            user = LangGraphUser(user_data)

        except Auth.exceptions.HTTPException as e:
            logger.warning(f"Authentication failed: {e.detail}")
            raise AuthenticationError(e.detail) from e

        except Exception as e:
            logger.error(f"Unexpected error during authentication: {e}", exc_info=True)
            raise AuthenticationError("Authentication system error") from e

        if user.identity == SYSTEM_USER_ID:
            logger.error("Auth handler returned the reserved identity; rejecting the request", identity=SYSTEM_USER_ID)
            raise AuthenticationError(f"Identity '{SYSTEM_USER_ID}' is reserved")

        logger.debug(f"Successfully authenticated user: {user.identity}")
        return credentials, user


@functools.lru_cache(maxsize=1)
def get_auth_backend() -> AuthenticationBackend:
    """
    Get authentication backend based on AUTH_TYPE environment variable.

    Cached so the auth module is loaded once at first use, not per-request.

    Returns:
        AuthenticationBackend instance

    Raises:
        AuthLoadError: AUTH_TYPE is unknown, or is ``custom`` with no auth module to load.
    """
    auth_type = settings.app.AUTH_TYPE or "noop"
    if auth_type not in _AUTH_TYPES:
        raise AuthLoadError(f"Unknown AUTH_TYPE={auth_type!r}. Use one of: {', '.join(_AUTH_TYPES)}")

    backend = LangGraphAuthBackend()
    if auth_type == "custom" and backend.auth_instance is None:
        raise AuthLoadError(
            "AUTH_TYPE=custom but 'auth.path' is not set, so every request would be served as anonymous"
        )
    logger.debug(f"Using auth backend with type: {auth_type}")
    return backend


def auth_module_configured() -> bool:
    """False when no auth module is loaded and every caller is served as 'anonymous'."""
    backend = get_auth_backend()
    return isinstance(backend, LangGraphAuthBackend) and backend.auth_instance is not None


def on_auth_error(conn: HTTPConnection, exc: AuthenticationError) -> JSONResponse:
    """
    Handle authentication errors in Agent Protocol format.

    Args:
        conn: HTTP connection
        exc: Authentication error

    Returns:
        JSON response with Agent Protocol error format
    """
    logger.warning(f"Authentication error for {conn.url}: {exc}")

    return JSONResponse(
        status_code=401,
        content=AgentProtocolError(
            error="unauthorized",
            message=str(exc),
            details={"authentication_required": True},
        ).model_dump(),
    )


def get_auth_instance() -> Auth | None:
    """Get the Auth instance from the cached backend.

    Delegates to get_auth_backend() so only one Auth instance exists
    per process.

    Returns:
        Auth instance or None if not configured/found
    """
    backend = get_auth_backend()
    if isinstance(backend, LangGraphAuthBackend):
        return backend.auth_instance
    logger.warning(
        "get_auth_instance() called but backend is not LangGraphAuthBackend: %s",
        type(backend).__name__,
    )
    return None
