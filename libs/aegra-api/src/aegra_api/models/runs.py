"""Run-related Pydantic models for Agent Protocol"""

import re
from datetime import datetime
from typing import Any, Literal, Self
from uuid import UUID

import structlog
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from pydantic.config import JsonDict

from aegra_api.models.enums import MULTITASK_DEFAULT, MultitaskStrategy
from aegra_api.utils.status_compat import public_run_status, validate_run_status

logger = structlog.getLogger(__name__)

# Constraints for ``RunCreate.metadata`` keys/values, enforced at request
# time so the OpenAPI schema is honest about what reaches OTEL.  Without
# these limits a tenant could submit thousands of keys, megabyte-scale
# values, or nested structures — all of which would either be silently
# dropped by ``merge_run_metadata`` or balloon span size past the OTEL
# collector limits.  Bounds chosen to be generous for legitimate use
# (tenant id, feature flag, environment, sub-agent type, ...) while
# closing the DoS surface.
_METADATA_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_METADATA_MAX_KEYS = 32
_METADATA_MAX_VALUE_LEN = 512

# LangGraph's checkpoint durability modes, declared here so the API contract does
# not shift when a langgraph upgrade adds a mode.
Durability = Literal["sync", "async", "exit"]

# Key names are caller-controlled, so the warning carries a bounded sample of them.
_UNKNOWN_KEYS_LOGGED = 20
_UNKNOWN_KEY_LOG_LEN = 64


def warn_unknown_keys(model: type[BaseModel], data: Any) -> None:
    """Log request keys ``model`` does not declare; Pydantic drops them without an error."""
    if not isinstance(data, dict):
        return
    unknown = sorted(str(key) for key in data if key not in model.model_fields)
    if not unknown:
        return
    logger.warning(
        "Ignoring unknown request fields",
        model=model.__name__,
        keys=[key[:_UNKNOWN_KEY_LOG_LEN] for key in unknown[:_UNKNOWN_KEYS_LOGGED]],
        count=len(unknown),
    )


class RunCreate(BaseModel):
    """Request model for creating runs"""

    assistant_id: str = Field(..., description="Assistant to execute")
    input: Any = Field(
        None,
        description="Input for the graph: any JSON value. Optional when resuming from a checkpoint.",
    )
    config: dict[str, Any] | None = Field(default_factory=dict, description="Execution config")
    context: dict[str, Any] | None = Field(default_factory=dict, description="Execution context")
    checkpoint: dict[str, Any] | None = Field(
        None,
        description="Checkpoint configuration (e.g., {'checkpoint_id': '...', 'checkpoint_ns': ''})",
    )
    checkpoint_id: UUID | None = Field(
        None,
        description="Checkpoint to run from. Short form of checkpoint={'checkpoint_id': ...}; 'checkpoint' wins if both set.",
    )
    durability: Durability | None = Field(
        None,
        description=(
            "When checkpoints are persisted: 'sync' before each next step starts, 'async' in the background "
            "while the next step runs (LangGraph default), 'exit' only once, when the run ends. "
            "Overrides the server default (checkpointer.durability)."
        ),
    )
    checkpoint_during: bool | None = Field(
        None,
        description="Deprecated alias for durability: true means 'async', false means 'exit'. 'durability' wins if both are set.",
    )
    stream: bool = Field(False, description="Enable streaming response")
    stream_mode: str | list[str] | None = Field(None, description="Requested stream mode(s)")
    on_disconnect: str | None = Field(
        None,
        description="Behavior on client disconnect: 'cancel' (default) or 'continue'.",
    )
    on_completion: Literal["delete", "keep"] | None = Field(
        None,
        description="Behavior after stateless run completes: 'delete' (default) removes the ephemeral thread, 'keep' preserves it.",
    )

    multitask_strategy: MultitaskStrategy | None = Field(
        None,
        description="How to handle a new run when the thread already has an active run. "
        "'enqueue' (default) queues it to run after; 'reject' returns 409; "
        "'interrupt' cancels the active run then starts this one; 'rollback' cancels the active "
        "run (kept as interrupted) and forks this run from the checkpoint preceding it, reverting "
        "that run's writes. With no active run every strategy simply starts the run. None defaults "
        "to 'enqueue'.",
    )
    webhook: str | None = Field(
        None,
        description=(
            "Absolute http(s) URL that receives a POST with the run, its final values and any error once the run "
            "reaches a terminal status. Must pass the server's webhooks.url policy; a URL the server will not call "
            "returns 422."
        ),
    )
    if_not_exists: Literal["create", "reject"] | None = Field(
        None,
        description=(
            "What to do when the thread does not exist: 'create' (default) creates it, 'reject' returns 404. "
            "LangGraph Platform defaults to 'reject'. A stateless run always gets its own thread, so the field "
            "has no effect there."
        ),
    )
    after_seconds: int | None = Field(
        None,
        ge=0,
        description="Delayed start is not supported yet: runs start at once, and a value above 0 returns 422.",
    )
    strict_resume: bool | None = Field(
        None,
        description="Strict resume is not supported yet: unmatched resume answers are not refused, and true returns 422.",
    )
    stream_resumable: bool | None = Field(
        None,
        description=(
            "Accepted for SDK compatibility and changes nothing: every stream can be rejoined with Last-Event-ID "
            "while the server keeps the run's replay buffer."
        ),
    )
    feedback_keys: list[str] | None = Field(
        None,
        description="Accepted and ignored: LangSmith feedback keys. Aegra traces through OpenTelemetry.",
    )
    langsmith_tracer: dict[str, Any] | None = Field(
        None,
        description="Accepted and ignored: LangSmith project routing. Aegra traces through OpenTelemetry.",
    )

    # Human-in-the-loop fields (core HITL functionality)
    command: dict[str, Any] | None = Field(
        None,
        description="Command for resuming interrupted runs with state updates or navigation",
    )
    interrupt_before: str | list[str] | None = Field(
        None,
        description="Nodes to interrupt immediately before they get executed. Use '*' for all nodes.",
    )
    interrupt_after: str | list[str] | None = Field(
        None,
        description="Nodes to interrupt immediately after they get executed. Use '*' for all nodes.",
    )

    # Subgraph configuration
    stream_subgraphs: bool | None = Field(
        False,
        description="Whether to include subgraph events in streaming. When True, includes events from all subgraphs. When False (default when None), excludes subgraph events. Defaults to False for backwards compatibility.",
    )

    # Request metadata (top-level in payload).  Reaches OTEL trace
    # attributes as ``langfuse.trace.metadata.<key>`` (and the
    # OpenInference ``metadata.<key>`` alias on Phoenix targets).  The
    # field is annotated ``dict[str, Any]`` rather than a primitive
    # union so a malformed payload produces one actionable 422 message
    # from ``validate_metadata_shape`` instead of N parallel union-arm
    # errors (one per primitive type Pydantic tries) per offending key.
    metadata: dict[str, Any] | None = Field(
        None,
        description=(
            "Request metadata propagated to OTEL trace attributes "
            "(``langfuse.trace.metadata.<key>``).  Keys must match "
            "``[A-Za-z0-9_-]{1,64}``.  Values must be primitive "
            "(``str``, ``int``, ``float``, ``bool``); string values are "
            "capped at 512 characters.  Maximum 32 keys.  Use this for "
            "filterable attributes (tenant, feature flag, environment, "
            "sub-agent type) rather than payload data."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _warn_on_unknown_keys(cls, data: Any) -> Any:
        warn_unknown_keys(cls, data)
        return data

    @field_validator("after_seconds", mode="after")
    @classmethod
    def reject_delayed_start(cls, after_seconds: int | None) -> int | None:
        """A delay the server would not honor is an error, not a run that starts at once."""
        if after_seconds:
            raise ValueError("after_seconds is not supported yet: runs start immediately. Omit it or send 0.")
        return after_seconds

    @field_validator("strict_resume", mode="after")
    @classmethod
    def reject_strict_resume(cls, strict_resume: bool | None) -> bool | None:
        """A caller asking for this guard must not get a run without it."""
        if strict_resume:
            raise ValueError("strict_resume is not supported yet. Omit it or send false.")
        return strict_resume

    @field_validator("metadata", mode="after")
    @classmethod
    def validate_metadata_shape(
        cls,
        metadata: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Enforce key shape, key count, value type, and string-value length.

        Validation runs entirely here (rather than relying on a primitive
        union on the field type) so each violation produces one clear
        error message instead of N parallel union-arm errors per offending
        key — easier for clients to surface to humans.
        """
        if metadata is None:
            return None
        if len(metadata) > _METADATA_MAX_KEYS:
            raise ValueError(f"metadata exceeds {_METADATA_MAX_KEYS} keys (got {len(metadata)})")
        for key, value in metadata.items():
            if not _METADATA_KEY_RE.match(key):
                raise ValueError(f"metadata key {key!r} must match {_METADATA_KEY_RE.pattern}")
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError(
                    f"metadata value for key {key!r} must be str/int/float/bool, got {type(value).__name__}"
                )
            if isinstance(value, str) and len(value) > _METADATA_MAX_VALUE_LEN:
                raise ValueError(f"metadata value for key {key!r} exceeds {_METADATA_MAX_VALUE_LEN} characters")
        return metadata

    @model_validator(mode="after")
    def validate_input_command_exclusivity(self) -> Self:
        """Ensure input and command are mutually exclusive."""
        # Empty input dict alongside command: drop it for frontend compatibility.
        if self.input is not None and self.command is not None:
            if self.input == {}:
                self.input = None
            else:
                raise ValueError("Cannot specify both 'input' and 'command' - they are mutually exclusive")
        # Checkpoint-only resume keeps input=None so Pregel resumes from next=[...]
        # instead of restarting from __start__ with an empty input.
        has_checkpoint = self.checkpoint is not None or self.checkpoint_id is not None
        if self.input is None and self.command is None and not has_checkpoint:
            raise ValueError("Must specify at least one of 'input', 'command', or 'checkpoint'")
        return self


class RunsCancel(BaseModel):
    """Selector for ``POST /runs/cancel``: a status filter, or thread_id plus run_ids."""

    status: Literal["pending", "running", "all"] | None = Field(
        None, description="Cancel every active run of the caller in this status. 'all' means pending and running."
    )
    thread_id: str | None = Field(None, description="Thread that owns the runs listed in run_ids.")
    run_ids: list[str] | None = Field(None, description="Runs to cancel; requires thread_id.")

    @model_validator(mode="after")
    def validate_exactly_one_selector(self) -> Self:
        """Reject a half-filled selector: the handler reads one branch and would
        ignore the rest, so {status, thread_id} would cancel every matching run."""
        by_status = self.status is not None
        complete_ids = self.thread_id is not None and self.run_ids is not None
        any_ids = self.thread_id is not None or self.run_ids is not None
        if by_status == any_ids or (any_ids and not complete_ids):
            raise ValueError("Provide either 'status' or both 'thread_id' and 'run_ids'")
        return self


class Run(BaseModel):
    """Run entity model

    Status values: pending, running, error, success, timeout, interrupted.
    A run parked behind another (internal 'queued') is reported as 'pending'.
    """

    model_config = ConfigDict(from_attributes=True)

    run_id: str = Field(..., description="Unique identifier for the run.")
    thread_id: str = Field(..., description="Thread this run belongs to.")
    assistant_id: str = Field(..., description="Assistant that is executing this run.")
    status: str = Field(
        "pending",
        description="Current run status: pending (includes runs enqueued behind another run), running, error, success, timeout, or interrupted.",
    )
    input: Any = Field(None, description="Input provided to the run: any JSON value. None for checkpoint-only resume.")
    output: Any = Field(
        None, description="Final output produced by the run: any JSON value, or null if not yet complete."
    )
    error_message: str | None = Field(None, description="Error message if the run failed.")
    config: dict[str, Any] | None = Field(
        default_factory=dict, description="Configuration passed to the graph at runtime."
    )
    context: dict[str, Any] | None = Field(
        default_factory=dict, description="Context variables available during execution."
    )
    user_id: str = Field(..., description="Identifier of the user who owns this run.")
    created_at: datetime = Field(..., description="Timestamp when the run was created.")
    updated_at: datetime = Field(..., description="Timestamp when the run was last updated.")
    multitask_strategy: MultitaskStrategy = Field(
        MULTITASK_DEFAULT, description="How the run was admitted against the thread's other runs (see RunCreate)."
    )

    @field_validator("status", mode="before")
    @classmethod
    def validate_status(cls, v: str) -> str:
        """Validate status conforms to API specification."""
        if not isinstance(v, str):
            raise ValueError(f"Status must be a string, got {type(v)}")
        return validate_run_status(public_run_status(v))


def _drop_required(schema: JsonDict) -> None:
    schema.pop("required", None)


class RunListItem(Run):
    """A run in the thread runs list. With `select`, only the selected fields are present."""

    # Schema only: a `select` row omits fields Run requires, so strict generated clients would reject it.
    model_config = ConfigDict(from_attributes=True, json_schema_extra=_drop_required)


# Every Run field; a drift test keeps this in step with the model.
RunSelectField = Literal[
    "run_id",
    "thread_id",
    "assistant_id",
    "status",
    "input",
    "output",
    "error_message",
    "config",
    "context",
    "user_id",
    "created_at",
    "updated_at",
    "multitask_strategy",
]


class RunStatus(BaseModel):
    """Simple run status response"""

    run_id: str = Field(..., description="Unique identifier for the run.")
    status: str = Field(..., description="Current run status value.")

    message: str | None = Field(None, description="Optional human-readable status message.")
