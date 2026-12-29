"""Thread-related Pydantic models for Agent Protocol"""

import re
from datetime import datetime
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator
from pydantic.json_schema import JsonDict

from aegra_api.models.entity_ids import ENTITY_ID_PATTERN, MAX_ENTITY_ID_LENGTH
from aegra_api.models.search_limit import (
    resolve_search_limit,
    search_limit_json_schema_extra,
)
from aegra_api.utils.json_path import (
    EXTRACT_ROOTS,
    MAX_EXTRACT_PATH_LENGTH,
    MAX_EXTRACT_PATH_STEPS,
    parse_extract_path,
)
from aegra_api.utils.status_compat import validate_thread_status

# Upper bound keeping now + timedelta(minutes=ttl) finite and timedelta-safe
# (timedelta.max is ~1.44e9 minutes); rejects inf/1e308 at validation time.
MAX_TTL_MINUTES = 1_000_000_000

MAX_THREAD_ID_LENGTH = MAX_ENTITY_ID_LENGTH


class ThreadTTLSpec(BaseModel):
    """Per-thread TTL override supplied on thread creation.

    The langgraph SDK sends the minutes value as "ttl" while issue #288 names
    it "default_ttl" — AliasChoices accepts both spellings.
    """

    model_config = ConfigDict(populate_by_name=True)

    default_ttl: float | None = Field(
        None,
        gt=0,
        le=MAX_TTL_MINUTES,
        validation_alias=AliasChoices("default_ttl", "ttl"),
        description='Thread TTL in minutes; also accepted under the key "ttl" (LangGraph SDK '
        "compatibility). Falls back to the server default when omitted",
    )
    strategy: Literal["delete", "keep_latest"] | None = Field(
        None,
        description="Expiry strategy: 'delete' removes the thread, 'keep_latest' prunes history",
    )


class ThreadCreate(BaseModel):
    """Request model for creating threads"""

    model_config = ConfigDict(populate_by_name=True)

    metadata: dict[str, Any] | None = Field(None, description="Thread metadata")
    initial_state: dict[str, Any] | None = Field(None, description="LangGraph initial state")
    thread_id: str | None = Field(
        None,
        alias="threadId",
        min_length=1,
        max_length=MAX_THREAD_ID_LENGTH,
        pattern=ENTITY_ID_PATTERN,
        description=(
            "Optional client-provided thread ID for idempotent creation. "
            "Omit or null to let the server generate a UUID. "
            f"When set, 1–{MAX_THREAD_ID_LENGTH} characters and not blank "
            "(must fit PostgreSQL btree keys uncompressed)."
        ),
    )
    if_exists: str | None = Field(
        "raise",
        alias="ifExists",
        description="Behavior when thread exists: 'raise' (default) or 'do_nothing'",
    )
    ttl: ThreadTTLSpec | None = Field(
        None,
        description="Per-thread TTL override; requires TTL to be configured server-side or default_ttl set",
    )


class ThreadUpdate(BaseModel):
    """Request model for updating threads"""

    metadata: dict[str, Any] | None = Field(None, description="Thread metadata to update")


class ThreadPruneRequest(BaseModel):
    """Request body for POST /threads/prune"""

    thread_ids: list[str] = Field(..., description="Threads to prune. Ids the caller cannot see are skipped.")
    strategy: Literal["delete", "keep_latest"] = Field(
        "delete",
        description="'delete' removes the threads entirely; 'keep_latest' keeps each thread and its latest state.",
    )


class ThreadPruneResponse(BaseModel):
    """Response model for POST /threads/prune"""

    pruned_count: int = Field(0, description="Threads deleted or pruned by this request")
    deleted: int = Field(0, description="Threads fully deleted (strategy 'delete')")
    pruned: int = Field(0, description="Threads whose history was pruned (strategy 'keep_latest')")


class ThreadSummary(BaseModel):
    """Thread entity without its state, for the unpaginated GET /threads listing

    Status values: idle, busy, interrupted, error
    """

    model_config = ConfigDict(from_attributes=True)

    thread_id: str = Field(..., description="Unique identifier for the thread.")
    status: str = Field("idle", description="Current thread status: idle, busy, interrupted, or error.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Arbitrary metadata attached to the thread.")
    user_id: str = Field(..., description="Identifier of the user who owns this thread.")
    created_at: datetime = Field(..., description="Timestamp when the thread was created.")
    updated_at: datetime = Field(..., description="Timestamp when the thread was last updated.")

    @field_validator("status", mode="before")
    @classmethod
    def validate_status(cls, v: str) -> str:
        """Validate status conforms to API specification."""
        if not isinstance(v, str):
            raise ValueError(f"Status must be a string, got {type(v)}")
        return validate_thread_status(v)


class Thread(ThreadSummary):
    """Thread entity model, with the latest checkpoint's values and interrupts"""

    values: dict[str, Any] | None = Field(
        None,
        description="State values of the latest checkpoint, refreshed when a run ends or the state is updated. "
        "Null until then.",
    )
    interrupts: dict[str, list[dict[str, Any]]] = Field(
        default_factory=dict,
        description="Pending interrupts of the latest checkpoint, keyed by the id of the task that raised them.",
    )


class ThreadList(BaseModel):
    """Response model for listing threads"""

    threads: list[ThreadSummary]
    total: int


def _drop_required(schema: JsonDict) -> None:
    schema.pop("required", None)


class ThreadSearchItem(Thread):
    """A thread in search results. With `select`, only the selected fields are present."""

    # Schema only: a `select` row omits fields Thread requires, so strict generated clients would reject it.
    model_config = ConfigDict(from_attributes=True, json_schema_extra=_drop_required)

    extracted: dict[str, Any] | None = Field(
        None, description="Values read by the request's `extract` paths, keyed by alias. Present only with `extract`."
    )


# Every Thread field except the owner; a drift test keeps this in step with the model.
ThreadSelectField = Literal["thread_id", "status", "metadata", "created_at", "updated_at", "values", "interrupts"]

MAX_EXTRACT_PATHS = 10
# Every returned row repeats each alias as a key in `extracted`.
MAX_EXTRACT_ALIAS_LENGTH = 64
_EXTRACT_ALIAS_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
# An alias equal to a thread field would read as that field to a client merging `extracted` into the thread.
_RESERVED_EXTRACT_ALIASES: frozenset[str] = frozenset(ThreadSearchItem.model_fields) | {"config", "context"}


class ThreadSearchRequest(BaseModel):
    """Request model for thread search"""

    metadata: dict[str, Any] | None = Field(None, description="Metadata filters")
    status: str | None = Field(None, description="Thread status filter (idle, busy, interrupted, error)")
    values: dict[str, Any] | None = Field(
        None, description="State values filter: threads whose latest values contain these key-value pairs."
    )
    ids: list[str] | None = Field(None, description="Only threads with these IDs. An empty list filters nothing.")
    select: list[ThreadSelectField] | None = Field(
        None,
        description="Thread fields to return. Omit, or send an empty list, to return every field.",
    )
    extract: dict[str, str] | None = Field(
        None,
        description=f"Up to {MAX_EXTRACT_PATHS} paths to read from each thread, keyed by alias "
        f"(at most {MAX_EXTRACT_ALIAS_LENGTH} characters), e.g. "
        '`{"last_message": "values.messages[-1]"}`. Paths start at '
        f"{', '.join(f'`{root}`' for root in EXTRACT_ROOTS)} and use `.key` and `[index]` steps; "
        f"negative indexes count from the end. A path is at most {MAX_EXTRACT_PATH_LENGTH} characters and "
        f"{MAX_EXTRACT_PATH_STEPS} steps. Results go under `extracted`; a path that is missing reads null.",
    )
    # None default + validate_default so omitted and JSON null share one resolver.
    limit: int | None = Field(
        default=None,
        ge=1,
        validate_default=True,
        description="Maximum results",
        json_schema_extra=search_limit_json_schema_extra,
    )
    offset: int | None = Field(0, ge=0, description="Results offset")
    order_by: str | None = Field(
        "created_at DESC",
        deprecated=True,
        description="DEPRECATED: use sort_by + sort_order. Legacy single-field form, e.g. 'updated_at ASC'.",
    )
    sort_by: Literal["thread_id", "status", "created_at", "updated_at"] | None = Field(
        None,
        description="Field to sort by (SDK-compatible). Takes precedence over order_by.",
    )
    sort_order: Literal["asc", "desc"] | None = Field(
        None,
        description="Sort direction (SDK-compatible). Defaults to 'desc' when sort_by is set.",
    )

    @field_validator("limit")
    @classmethod
    def validate_limit(cls: type["ThreadSearchRequest"], v: int | None) -> int:
        return resolve_search_limit(v)

    @field_validator("status")
    @classmethod
    def validate_status(cls, v: str | None) -> str | None:
        """Validate status filter conforms to API specification."""
        if v is not None:
            return validate_thread_status(v)
        return v

    @field_validator("select")
    @classmethod
    def dedupe_select(
        cls: type["ThreadSearchRequest"], v: list[ThreadSelectField] | None
    ) -> list[ThreadSelectField] | None:
        return list(dict.fromkeys(v)) if v else None

    @field_validator("ids")
    @classmethod
    def empty_ids_filter_nothing(cls: type["ThreadSearchRequest"], v: list[str] | None) -> list[str] | None:
        return v or None

    @field_validator("extract")
    @classmethod
    def validate_extract(cls: type["ThreadSearchRequest"], v: dict[str, str] | None) -> dict[str, str] | None:
        if v is None:
            return None
        if len(v) > MAX_EXTRACT_PATHS:
            raise ValueError(f"extract takes at most {MAX_EXTRACT_PATHS} paths, got {len(v)}")
        for alias, path in v.items():
            if len(alias) > MAX_EXTRACT_ALIAS_LENGTH:
                raise ValueError(
                    f"extract alias is {len(alias)} characters long; the limit is {MAX_EXTRACT_ALIAS_LENGTH}"
                )
            if not _EXTRACT_ALIAS_RE.fullmatch(alias):
                raise ValueError(f"extract alias {alias!r} must match ^[a-zA-Z_][a-zA-Z0-9_]*$")
            if alias in _RESERVED_EXTRACT_ALIASES:
                raise ValueError(f"extract alias {alias!r} is a thread field name; pick another alias")
            parse_extract_path(path)
        return v


class ThreadCountRequest(BaseModel):
    metadata: dict[str, Any] | None = Field(None, description="Metadata filters")
    values: dict[str, Any] | None = Field(
        None,
        description="Only count threads whose latest values contain these key-value pairs.",
    )
    status: str | None = Field(None, description="Thread status filter (idle, busy, interrupted, error)")

    @field_validator("status")
    @classmethod
    def validate_status(cls, v: str | None) -> str | None:
        """Validate status filter conforms to API specification."""
        if v is not None:
            return validate_thread_status(v)
        return v


class ThreadSearchResponse(BaseModel):
    """Response model for thread search"""

    threads: list[Thread]
    total: int
    limit: int
    offset: int


class ThreadCheckpoint(BaseModel):
    """Checkpoint identifier for thread history"""

    checkpoint_id: str | None = None
    thread_id: str | None = None
    checkpoint_ns: str | None = ""


class ThreadCheckpointPostRequest(BaseModel):
    """Request model for fetching thread checkpoint"""

    checkpoint: ThreadCheckpoint = Field(description="Checkpoint to fetch")
    subgraphs: bool | None = Field(False, description="Include subgraph states")


class ThreadState(BaseModel):
    """Thread state model for history endpoint"""

    values: dict[str, Any] = Field(description="Channel values (messages, etc.)")
    next: list[str] = Field(default_factory=list, description="Next nodes to execute")
    tasks: list[dict[str, Any]] = Field(default_factory=list, description="Tasks to execute")
    interrupts: list[dict[str, Any]] = Field(default_factory=list, description="Interrupt data")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Checkpoint metadata")
    created_at: datetime | None = Field(None, description="Timestamp of state creation")
    checkpoint: ThreadCheckpoint = Field(description="Current checkpoint")
    parent_checkpoint: ThreadCheckpoint | None = Field(None, description="Parent checkpoint")
    checkpoint_id: str | None = Field(None, description="Checkpoint ID (for backward compatibility)")
    parent_checkpoint_id: str | None = Field(None, description="Parent checkpoint ID (for backward compatibility)")


class ThreadStateUpdate(BaseModel):
    """Request model for updating thread state"""

    values: dict[str, Any] | list[dict[str, Any]] | None = Field(
        None, description="The values to update the state with"
    )
    checkpoint: dict[str, Any] | None = Field(None, description="The checkpoint to update the state of")
    checkpoint_id: str | None = Field(None, description="Optional checkpoint ID to update from")
    as_node: str | None = Field(None, description="Update the state as if this node had just executed")
    # Also support query-like parameters for GET-like behavior via POST
    subgraphs: bool | None = Field(False, description="Include states from subgraphs")
    checkpoint_ns: str | None = Field(None, description="Checkpoint namespace")


class ThreadStateUpdateResponse(BaseModel):
    """Response model for thread state update"""

    checkpoint: dict[str, Any] = Field(description="The checkpoint that was created/updated")


class ThreadHistoryRequest(BaseModel):
    """Request model for thread history endpoint"""

    limit: int | None = Field(10, ge=1, le=1000, description="Number of states to return")
    before: dict[str, Any] | str | None = Field(
        None,
        description="Return states before this checkpoint (checkpoint ID string, raw checkpoint dict, or RunnableConfig with 'configurable' key)",
    )
    metadata: dict[str, Any] | None = Field(None, description="Filter by metadata")
    checkpoint: dict[str, Any] | None = Field(None, description="Checkpoint for subgraph filtering")
    subgraphs: bool | None = Field(False, description="Include states from subgraphs")
    checkpoint_ns: str | None = Field(None, description="Checkpoint namespace")
