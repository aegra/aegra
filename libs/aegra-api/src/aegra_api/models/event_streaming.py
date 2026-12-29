"""Request models for Agent Protocol v2 event streaming endpoints."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field

# The SDKs send one shared stream the union of every open subagent scope, so a
# wide fan-out needs one entry per subagent.
MAX_STREAM_NAMESPACES = 1000
# One segment per level of subgraph nesting.
MAX_NAMESPACE_SEGMENTS = 32
# A segment is `<node name>:<task uuid>`; the uuid part takes 37 characters.
MAX_NAMESPACE_SEGMENT_LENGTH = 512

NamespaceSegment = Annotated[str, Field(max_length=MAX_NAMESPACE_SEGMENT_LENGTH)]
NamespacePrefix = Annotated[list[NamespaceSegment], Field(max_length=MAX_NAMESPACE_SEGMENTS)]


class EventStreamRequest(BaseModel):
    """Body for ``POST /threads/{thread_id}/stream/events``.

    Thread-scoped, matching the LangGraph SDK: no run id — the stream
    carries events for whatever run(s) execute on the thread.
    """

    channels: list[str] = Field(..., description="Channels to subscribe to (e.g. messages, values, lifecycle).")
    namespaces: list[NamespacePrefix] | None = Field(
        None,
        max_length=MAX_STREAM_NAMESPACES,
        description=f"Subgraph namespace prefixes to include: at most {MAX_STREAM_NAMESPACES} prefixes of at most "
        f"{MAX_NAMESPACE_SEGMENTS} segments, each segment at most {MAX_NAMESPACE_SEGMENT_LENGTH} characters.",
    )
    depth: int | None = Field(None, ge=0, description="Max subgraph nesting depth to include.")
    since: int | None = Field(
        None,
        ge=0,
        description="Last seq the client saw; a matching replay prefix is skipped on resume.",
    )


class ThreadCommand(BaseModel):
    """Body for ``POST /threads/{thread_id}/commands`` (JSON-RPC style)."""

    id: int = Field(..., description="Client-assigned command id, echoed in the response.")
    method: str = Field(..., description="Command method, e.g. run.start or input.respond.")
    params: dict[str, Any] = Field(default_factory=dict, description="Method parameters.")
