import copy
from collections.abc import Mapping
from typing import Any

import structlog
from langchain_core.runnables.config import CONFIG_KEYS
from langgraph.types import Command, Send

from aegra_api.core.serializers.langgraph import normalize_message_roles, normalize_messages

logger = structlog.getLogger(__name__)

# Set by the server on every run. The checkpointer keys on thread_id and graphs trust the rest, so a
# value from a request, an assistant config or a checkpoint is dropped, never honored.
AUTH_USER_CONFIG_KEYS: frozenset[str] = frozenset(
    {"langgraph_auth_user", "langgraph_auth_user_id", "langgraph_auth_permissions"}
)
SERVER_OWNED_CONFIG_KEYS: frozenset[str] = (
    frozenset({"thread_id", "run_id", "assistant_id", "graph_id"}) | AUTH_USER_CONFIG_KEYS
)

# Caller shorthand, server-owned only when an auth module runs. Without one every caller is
# "anonymous", and a client may name its own user here, as LangGraph templates do.
USER_SHORTHAND_KEYS: frozenset[str] = frozenset({"user_id", "user_display_name"})

# A client `checkpoint` may only pick a checkpoint inside the thread the server pinned.
CHECKPOINT_KEYS: frozenset[str] = frozenset({"checkpoint_id", "checkpoint_ns", "checkpoint_map"})

# JSON cannot carry a callback handler, and LangChain fails the run on a dict.
_DROPPED_ROOT_KEYS: frozenset[str] = frozenset({"callbacks"})


def sanitize_client_config(
    config: Mapping[str, Any] | None, *, server_owned: frozenset[str] = SERVER_OWNED_CONFIG_KEYS
) -> dict[str, Any]:
    """Copy a client run config, dropping `server_owned`, `__` and callback keys.

    Root shorthand moves into `configurable` (explicit value wins), or LangGraph copies it over pinned values.
    """
    source = copy.deepcopy(dict(config or {}))
    configurable = source.pop("configurable", None) or {}
    metadata = source.pop("metadata", None) or {}
    if not isinstance(configurable, Mapping):
        raise ValueError("`config.configurable` must be a mapping")
    if not isinstance(metadata, Mapping):
        raise ValueError("`config.metadata` must be a mapping")

    root = {k: v for k, v in source.items() if k in CONFIG_KEYS}
    configurable = {**{k: v for k, v in source.items() if k not in CONFIG_KEYS and v is not None}, **configurable}
    dropped = sorted(
        {k for k in root if k in server_owned or k in _DROPPED_ROOT_KEYS}
        | {k for k in configurable if k in server_owned or k.startswith("__")}
        | {f"metadata.{k}" for k in metadata if k in server_owned}
    )
    if dropped:
        logger.warning("Dropped reserved keys from a client run config", keys=dropped)

    sanitized = {k: v for k, v in root.items() if k not in server_owned and k not in _DROPPED_ROOT_KEYS}
    sanitized["configurable"] = {
        k: v for k, v in configurable.items() if k not in server_owned and not k.startswith("__")
    }
    if metadata:
        sanitized["metadata"] = {k: v for k, v in metadata.items() if k not in server_owned}
    return sanitized


def checkpoint_coordinates(checkpoint: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep only the keys of a client `checkpoint` that pick a checkpoint inside the pinned thread."""
    return {k: v for k, v in (checkpoint or {}).items() if k in CHECKPOINT_KEYS and v is not None}


def map_command_to_langgraph(cmd: dict[str, Any]) -> Command:
    """Convert an API command dict to a LangGraph Command object."""
    goto = cmd.get("goto")
    if goto is not None and not isinstance(goto, list):
        goto = [goto]

    cmd_update = normalize_message_roles(cmd.get("update"))
    if isinstance(cmd_update, (tuple, list)) and all(
        isinstance(t, (tuple, list)) and len(t) == 2 and isinstance(t[0], str) for t in cmd_update
    ):
        cmd_update = [(key, normalize_messages(value) if key == "messages" else value) for key, value in cmd_update]

    return Command(
        update=cmd_update,
        goto=(
            [it if isinstance(it, str) else Send(it["node"], normalize_message_roles(it.get("input"))) for it in goto]
            if goto
            else None
        ),
        resume=cmd.get("resume"),
    )


def _should_skip_event(raw_event: Any) -> bool:
    """Check if an event should be skipped based on langsmith:nostream tag"""
    try:
        # Check if the event has metadata with tags containing 'langsmith:nostream'
        if isinstance(raw_event, tuple) and len(raw_event) >= 2:
            # For tuple events, check the third element (metadata tuple)
            metadata_tuple = raw_event[len(raw_event) - 1]
            if isinstance(metadata_tuple, tuple) and len(metadata_tuple) >= 2:
                # Get the second item in the metadata tuple
                metadata = metadata_tuple[1]
                if isinstance(metadata, dict) and "tags" in metadata:
                    tags = metadata["tags"]
                    if isinstance(tags, list) and "langsmith:nostream" in tags:
                        return True
        return False
    except Exception:
        # If we can't parse the event structure, don't skip it
        return False


def _merge_jsonb(*objects: dict) -> dict:
    """Mimics PostgreSQL's JSONB merge behavior"""
    result = {}
    for obj in objects:
        if obj is not None:
            result.update(copy.deepcopy(obj))
    return result


async def _filter_context_by_schema(context: dict[str, Any], context_schema: dict | None) -> dict[str, Any]:
    """Filter context parameters based on the context schema."""
    if not context_schema or not context:
        return context

    # Extract valid properties from the schema
    properties = context_schema.get("properties", {})
    if not properties:
        return context

    # Filter context to only include parameters defined in the schema
    filtered_context = {}
    for key, value in context.items():
        if key in properties:
            filtered_context[key] = value
        else:
            await logger.adebug(
                f"Filtering out context parameter '{key}' not found in context schema",
                context_key=key,
                available_keys=list(properties.keys()),
            )

    return filtered_context
