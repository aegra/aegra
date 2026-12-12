"""Unit tests for graph factory classification, runtime construction, and dispatch."""

import dataclasses
import inspect
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import Mock, patch

import pytest
from langgraph.graph import StateGraph
from langgraph.pregel import Pregel
from langgraph_sdk.runtime import (
    ServerRuntime,
    _ExecutionRuntime,
    _ReadRuntime,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from structlog.testing import capture_logs

from aegra_api.services.graph_factory import (
    _FACTORY_CONTEXT_TYPES,
    _FACTORY_KWARGS,
    ContextValidationError,
    _classify_factory,
    _context_errors,
    _extract_context_type,
    _is_runtime_annotation,
    build_server_runtime,
    classify_factory,
    clear_factory_registry,
    coerce_context,
    generate_graph,
    invoke_factory,
    is_factory,
    is_for_execution,
    restrict_to_declared_context,
    validate_context,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_factory_registry() -> Iterator[None]:
    """Ensure the factory registry is clean before and after each test."""
    _FACTORY_KWARGS.clear()
    _FACTORY_CONTEXT_TYPES.clear()
    try:
        yield
    finally:
        _FACTORY_KWARGS.clear()
        _FACTORY_CONTEXT_TYPES.clear()


# ---------------------------------------------------------------------------
# _is_runtime_annotation
# ---------------------------------------------------------------------------


class TestIsRuntimeAnnotation:
    """Test runtime annotation detection."""

    def test_empty_annotation(self) -> None:
        assert _is_runtime_annotation(inspect.Parameter.empty) is False

    def test_server_runtime_type_alias(self) -> None:
        assert _is_runtime_annotation(ServerRuntime) is True

    def test_execution_runtime_class(self) -> None:
        assert _is_runtime_annotation(_ExecutionRuntime) is True

    def test_read_runtime_class(self) -> None:
        assert _is_runtime_annotation(_ReadRuntime) is True

    def test_unrelated_type(self) -> None:
        assert _is_runtime_annotation(str) is False
        assert _is_runtime_annotation(dict) is False

    def test_none_type(self) -> None:
        assert _is_runtime_annotation(None) is False

    def test_non_type_object(self) -> None:
        assert _is_runtime_annotation(42) is False
        assert _is_runtime_annotation("ServerRuntime") is False


# ---------------------------------------------------------------------------
# classify_factory / _classify_factory
# ---------------------------------------------------------------------------


class TestClassifyFactory:
    """Test factory classification by parameter signature."""

    def test_classify_no_params(self) -> None:
        """0-arg factory — no dispatch hook registered."""

        def make_graph() -> None:
            pass

        hook, ctx_type = _classify_factory(make_graph)
        assert hook is None
        assert ctx_type is None

    def test_classify_config_param_no_annotation(self) -> None:
        """1-param factory without annotation → treated as config factory."""

        def make_graph(config) -> None:
            pass

        hook, ctx_type = _classify_factory(make_graph)
        assert hook is not None
        assert ctx_type is None
        kwargs = hook({"key": "val"}, Mock())
        assert kwargs == {"config": {"key": "val"}}

    def test_classify_config_param_dict_annotation(self) -> None:
        """1-param factory with dict annotation → treated as config factory."""

        def make_graph(config: dict[str, Any]) -> None:
            pass

        hook, ctx_type = _classify_factory(make_graph)
        assert hook is not None
        assert ctx_type is None
        mock_runtime = Mock()
        kwargs = hook({"configurable": {}}, mock_runtime)
        assert kwargs == {"config": {"configurable": {}}}

    def test_classify_runtime_param(self) -> None:
        """1-param factory with ServerRuntime annotation → runtime factory."""

        def make_graph(runtime: ServerRuntime) -> None:
            pass

        hook, ctx_type = _classify_factory(make_graph)
        assert hook is not None
        assert ctx_type is None  # plain ServerRuntime, no T
        mock_runtime = Mock()
        kwargs = hook({}, mock_runtime)
        assert kwargs == {"runtime": mock_runtime}

    def test_classify_runtime_param_execution(self) -> None:
        """1-param factory with _ExecutionRuntime annotation → runtime factory."""

        def make_graph(rt: _ExecutionRuntime) -> None:
            pass

        hook, _ctx_type = _classify_factory(make_graph)
        assert hook is not None

    def test_classify_runtime_param_read(self) -> None:
        """1-param factory with _ReadRuntime annotation → runtime factory."""

        def make_graph(rt: _ReadRuntime) -> None:
            pass

        hook, _ctx_type = _classify_factory(make_graph)
        assert hook is not None

    def test_classify_both_params_runtime_first(self) -> None:
        """2-param factory (runtime, config) — both are passed as kwargs."""

        def make_graph(runtime: ServerRuntime, config: dict) -> None:
            pass

        hook, ctx_type = _classify_factory(make_graph)
        assert hook is not None
        assert ctx_type is None
        mock_runtime = Mock()
        config = {"configurable": {}}
        kwargs = hook(config, mock_runtime)
        assert kwargs == {"runtime": mock_runtime, "config": config}

    def test_classify_both_params_config_first(self) -> None:
        """2-param factory (config, runtime) — order doesn't matter for dispatch."""

        def make_graph(config: dict, runtime: ServerRuntime) -> None:
            pass

        hook, ctx_type = _classify_factory(make_graph)
        assert hook is not None
        assert ctx_type is None
        mock_runtime = Mock()
        config = {"configurable": {}}
        kwargs = hook(config, mock_runtime)
        assert kwargs == {"runtime": mock_runtime, "config": config}

    def test_classify_three_params_raises(self) -> None:
        """3+ params → ValueError."""

        def make_graph(a: ServerRuntime, b: dict, c: str) -> None:
            pass

        with pytest.raises(ValueError, match="must take 0, 1, or 2 arguments"):
            _classify_factory(make_graph)

    def test_classify_two_runtime_params_raises(self) -> None:
        """2 params both annotated as ServerRuntime → ValueError."""

        def make_graph(rt1: ServerRuntime, rt2: _ExecutionRuntime) -> None:
            pass

        with pytest.raises(ValueError, match="both annotated as ServerRuntime"):
            _classify_factory(make_graph)

    def test_classify_two_unannotated_params_raises(self) -> None:
        """2 params with no annotations → ValueError (neither is ServerRuntime)."""

        def make_graph(a, b) -> None:
            pass

        with pytest.raises(ValueError, match="neither is annotated as ServerRuntime"):
            _classify_factory(make_graph)


class TestClassifyFactoryRegistration:
    """Test the public classify_factory (with graph_id registration)."""

    def test_classify_registers_factory(self) -> None:
        def make_graph(config: dict) -> None:
            pass

        classify_factory(make_graph, "my_graph")
        assert is_factory("my_graph") is True

    def test_classify_no_arg_not_registered(self) -> None:
        def make_graph() -> None:
            pass

        classify_factory(make_graph, "my_graph")
        assert is_factory("my_graph") is False

    def test_classify_idempotent(self) -> None:
        """Calling classify_factory twice with the same graph_id is a no-op."""
        call_count = 0

        def make_graph(config: dict) -> None:
            nonlocal call_count
            call_count += 1

        classify_factory(make_graph, "my_graph")
        classify_factory(make_graph, "my_graph")  # second call should be a no-op
        assert is_factory("my_graph") is True


# ---------------------------------------------------------------------------
# is_factory / is_for_execution
# ---------------------------------------------------------------------------


class TestFactoryStateQueries:
    """Test is_factory and is_for_execution helpers."""

    def test_is_factory_registered(self) -> None:
        _FACTORY_KWARGS["test_graph"] = lambda c, r: {}
        assert is_factory("test_graph") is True

    def test_is_factory_not_registered(self) -> None:
        assert is_factory("unknown_graph") is False

    def test_is_for_execution_create_run(self) -> None:
        assert is_for_execution("threads.create_run") is True

    def test_is_for_execution_threads_update(self) -> None:
        assert is_for_execution("threads.update") is False

    def test_is_for_execution_threads_read(self) -> None:
        assert is_for_execution("threads.read") is False

    def test_is_for_execution_assistants_read(self) -> None:
        assert is_for_execution("assistants.read") is False


# ---------------------------------------------------------------------------
# build_server_runtime
# ---------------------------------------------------------------------------


class TestBuildServerRuntime:
    """Test ServerRuntime construction."""

    def test_build_execution_runtime(self) -> None:
        mock_store = Mock()
        mock_user = Mock()

        runtime = build_server_runtime(
            access_context="threads.create_run",
            store=mock_store,
            user=mock_user,
        )

        assert isinstance(runtime, _ExecutionRuntime)
        assert runtime.access_context == "threads.create_run"
        assert runtime.user is mock_user
        assert runtime.store is mock_store

    def test_build_read_runtime_threads_read(self) -> None:
        mock_store = Mock()
        mock_user = Mock()

        runtime = build_server_runtime(
            access_context="threads.read",
            store=mock_store,
            user=mock_user,
        )

        assert isinstance(runtime, _ReadRuntime)
        assert runtime.access_context == "threads.read"
        assert runtime.user is mock_user
        assert runtime.store is mock_store

    def test_build_read_runtime_threads_update(self) -> None:
        runtime = build_server_runtime(
            access_context="threads.update",
            store=Mock(),
        )
        assert isinstance(runtime, _ReadRuntime)

    def test_build_read_runtime_assistants_read(self) -> None:
        runtime = build_server_runtime(
            access_context="assistants.read",
            store=None,
        )
        assert isinstance(runtime, _ReadRuntime)
        assert runtime.store is None

    def test_build_runtime_no_user_no_auth_ctx(self) -> None:
        """When no user is passed and no auth context exists, user should be None."""
        with patch("aegra_api.services.graph_factory.get_auth_ctx", return_value=None):
            runtime = build_server_runtime(
                access_context="threads.create_run",
                store=Mock(),
            )
            assert runtime.user is None

    def test_build_runtime_no_user_falls_back_to_auth_ctx(self) -> None:
        """When no user is passed, falls back to auth context."""
        mock_auth_ctx = Mock()
        mock_auth_ctx.user = Mock(identity="ctx_user")

        with patch("aegra_api.services.graph_factory.get_auth_ctx", return_value=mock_auth_ctx):
            runtime = build_server_runtime(
                access_context="threads.create_run",
                store=Mock(),
            )
            assert runtime.user is mock_auth_ctx.user


# ---------------------------------------------------------------------------
# invoke_factory
# ---------------------------------------------------------------------------


class TestInvokeFactory:
    """Test factory invocation."""

    def test_an_unclassified_graph_id_is_refused_rather_than_called_bare(self) -> None:
        """A missing hook means fn and graph_id do not belong together.

        A zero-argument factory is resolved at load time, so it never arrives here.
        """
        factory = Mock()

        with pytest.raises(KeyError, match="no dispatch hook"):
            invoke_factory(factory, "unregistered_graph", {}, Mock())

        factory.assert_not_called()

    def test_a_factory_with_defaults_is_not_built_without_its_runtime(self) -> None:
        """Called bare, a factory whose parameters all default would build silently.

        It would see no config and no runtime, and build whatever it builds for a
        caller it knows nothing about, instead of failing.
        """
        calls: list[tuple[Any, Any]] = []

        def make_graph(config: dict[str, Any] | None = None, runtime: ServerRuntime | None = None) -> Mock:
            calls.append((config, runtime))
            return Mock()

        with pytest.raises(KeyError, match="no dispatch hook"):
            invoke_factory(make_graph, "unregistered_graph", {"configurable": {}}, Mock())

        assert calls == []

    def test_invoke_config_factory(self) -> None:
        """Config factory → called with config kwarg."""

        def make_graph(config: dict) -> str:
            return f"graph_with_{config.get('key')}"

        classify_factory(make_graph, "cfg_graph")
        config = {"key": "value"}

        result = invoke_factory(make_graph, "cfg_graph", config, Mock())

        assert result == "graph_with_value"

    def test_invoke_runtime_factory(self) -> None:
        """Runtime factory → called with runtime kwarg."""
        received_runtime = None

        def make_graph(runtime: ServerRuntime) -> str:
            nonlocal received_runtime
            received_runtime = runtime
            return "runtime_graph"

        classify_factory(make_graph, "rt_graph")
        mock_runtime = Mock()

        result = invoke_factory(make_graph, "rt_graph", {}, mock_runtime)

        assert result == "runtime_graph"
        assert received_runtime is mock_runtime

    def test_invoke_both_factory(self) -> None:
        """Factory with both config and runtime → called with both kwargs."""
        received: dict[str, Any] = {}

        def make_graph(config: dict, runtime: ServerRuntime) -> str:
            received["config"] = config
            received["runtime"] = runtime
            return "both_graph"

        classify_factory(make_graph, "both_graph")
        config = {"configurable": {"thread_id": "t1"}}
        mock_runtime = Mock()

        result = invoke_factory(make_graph, "both_graph", config, mock_runtime)

        assert result == "both_graph"
        assert received["config"] is config
        assert received["runtime"] is mock_runtime


# ---------------------------------------------------------------------------
# generate_graph
# ---------------------------------------------------------------------------


class TestGenerateGraph:
    """Test generate_graph helper for resolving factory return types."""

    @pytest.mark.asyncio
    async def test_pregel_passthrough(self) -> None:
        """Pregel instances are yielded directly."""
        mock_pregel = Mock(spec=Pregel)

        async with generate_graph(mock_pregel, "test") as result:
            assert result is mock_pregel

    @pytest.mark.asyncio
    async def test_stategraph_passthrough(self) -> None:
        """StateGraph instances are yielded directly (compilation happens upstream)."""
        mock_sg = Mock(spec=StateGraph)

        async with generate_graph(mock_sg, "test") as result:
            assert result is mock_sg

    @pytest.mark.asyncio
    async def test_async_context_manager(self) -> None:
        """Async context managers are entered and yielded."""
        sentinel = object()

        @asynccontextmanager
        async def factory_result() -> AsyncIterator[object]:
            yield sentinel

        async with generate_graph(factory_result(), "test") as result:
            assert result is sentinel

    @pytest.mark.asyncio
    async def test_coroutine(self) -> None:
        """Coroutines are awaited and yielded."""
        sentinel = object()

        async def coro() -> object:
            return sentinel

        async with generate_graph(coro(), "test") as result:
            assert result is sentinel

    @pytest.mark.asyncio
    async def test_plain_object(self) -> None:
        """Plain objects (e.g., already compiled graphs) are yielded as-is."""
        sentinel = {"i_am": "a_graph"}

        async with generate_graph(sentinel, "test") as result:
            assert result is sentinel


# ---------------------------------------------------------------------------
# clear_factory_registry
# ---------------------------------------------------------------------------


class TestClearFactoryRegistry:
    """Test factory registry cleanup."""

    def test_clear_specific(self) -> None:
        _FACTORY_KWARGS["g1"] = lambda c, r: {}
        _FACTORY_KWARGS["g2"] = lambda c, r: {}
        _FACTORY_CONTEXT_TYPES["g1"] = str
        _FACTORY_CONTEXT_TYPES["g2"] = int

        clear_factory_registry("g1")

        assert "g1" not in _FACTORY_KWARGS
        assert "g2" in _FACTORY_KWARGS
        assert "g1" not in _FACTORY_CONTEXT_TYPES
        assert "g2" in _FACTORY_CONTEXT_TYPES

    def test_clear_all(self) -> None:
        _FACTORY_KWARGS["g1"] = lambda c, r: {}
        _FACTORY_KWARGS["g2"] = lambda c, r: {}
        _FACTORY_CONTEXT_TYPES["g1"] = str
        _FACTORY_CONTEXT_TYPES["g2"] = int

        clear_factory_registry()

        assert len(_FACTORY_KWARGS) == 0
        assert len(_FACTORY_CONTEXT_TYPES) == 0

    def test_clear_nonexistent(self) -> None:
        """Clearing a non-existent graph_id is a no-op."""
        clear_factory_registry("nonexistent")

    def test_clear_empty_registry(self) -> None:
        """Clearing an empty registry is a no-op."""
        clear_factory_registry()


# ---------------------------------------------------------------------------
# _extract_context_type
# ---------------------------------------------------------------------------


class TestExtractContextType:
    """Test extraction of T from ServerRuntime[T] annotations."""

    def test_plain_server_runtime_returns_none(self) -> None:
        """Plain ``ServerRuntime`` (no parameterization) → None."""
        assert _extract_context_type(ServerRuntime) is None

    def test_parameterized_server_runtime(self) -> None:
        """``ServerRuntime[MyCtx]`` → MyCtx."""

        class MyCtx:
            pass

        assert _extract_context_type(ServerRuntime[MyCtx]) is MyCtx

    def test_union_with_none(self) -> None:
        """``None | ServerRuntime[MyCtx]`` → MyCtx."""

        class MyCtx:
            pass

        ann = None | ServerRuntime[MyCtx]
        assert _extract_context_type(ann) is MyCtx

    def test_empty_annotation(self) -> None:
        """Empty parameter annotation → None."""
        assert _extract_context_type(inspect.Parameter.empty) is None

    def test_non_runtime_annotation(self) -> None:
        """Non-runtime types → None."""
        assert _extract_context_type(str) is None
        assert _extract_context_type(dict[str, Any]) is None
        assert _extract_context_type(int) is None


# ---------------------------------------------------------------------------
# coerce_context
# ---------------------------------------------------------------------------


class _PydanticCtx(BaseModel):
    """Pydantic model for testing context coercion."""

    name: str
    value: int


@dataclasses.dataclass
class _DataclassCtx:
    """Dataclass for testing context coercion."""

    name: str
    value: int


class _StrictCtx(BaseModel):
    """Pydantic model that forbids unexpected keys."""

    model_config = ConfigDict(extra="forbid")

    name: str


class TestCoerceContext:
    """Test context coercion from raw dict to T."""

    def test_none_context_passthrough(self) -> None:
        """None context → None, regardless of registered type."""
        _FACTORY_CONTEXT_TYPES["g"] = _PydanticCtx
        assert coerce_context(None, "g") is None

    def test_no_registered_type_passthrough(self) -> None:
        """Unregistered graph_id → raw dict passthrough."""
        ctx = {"name": "test", "value": 42}
        result = coerce_context(ctx, "unregistered")
        assert result is ctx

    def test_registered_none_type_passthrough(self) -> None:
        """Registered with None type (plain ServerRuntime) → raw dict passthrough."""
        _FACTORY_CONTEXT_TYPES["g"] = None
        ctx = {"name": "test", "value": 42}
        result = coerce_context(ctx, "g")
        assert result is ctx

    def test_pydantic_coercion(self) -> None:
        """Pydantic BaseModel → model_validate(dict)."""
        _FACTORY_CONTEXT_TYPES["g"] = _PydanticCtx
        ctx = {"name": "test", "value": 42}

        result = coerce_context(ctx, "g")

        assert isinstance(result, _PydanticCtx)
        assert result.name == "test"
        assert result.value == 42

    def test_dataclass_coercion(self) -> None:
        """Dataclass → T(**dict)."""
        _FACTORY_CONTEXT_TYPES["g"] = _DataclassCtx
        ctx = {"name": "test", "value": 42}

        result = coerce_context(ctx, "g")

        assert isinstance(result, _DataclassCtx)
        assert result.name == "test"
        assert result.value == 42

    def test_pydantic_validation_error_raises(self) -> None:
        """Invalid data for a Pydantic model raises rather than degrading to the raw dict."""
        _FACTORY_CONTEXT_TYPES["g"] = _PydanticCtx

        with pytest.raises(ContextValidationError) as exc_info:
            coerce_context({"wrong_field": "nope"}, "g")

        assert exc_info.value.graph_id == "g"
        assert exc_info.value.context_type is _PydanticCtx

    def test_dataclass_missing_field_raises(self) -> None:
        """Missing fields for a dataclass raise rather than degrading to the raw dict."""
        _FACTORY_CONTEXT_TYPES["g"] = _DataclassCtx

        with pytest.raises(ContextValidationError):
            coerce_context({"name": "test"}, "g")  # missing 'value'

    def test_coercion_failure_logs_at_error(self) -> None:
        """A context that was never validated at the edge must be loud, not a warning."""
        _FACTORY_CONTEXT_TYPES["g"] = _PydanticCtx

        with capture_logs() as logs, pytest.raises(ContextValidationError):
            coerce_context({"wrong_field": "nope"}, "g")

        entries = [entry for entry in logs if entry["event"] == "context_coercion_failed"]
        assert len(entries) == 1
        assert entries[0]["log_level"] == "error"
        assert entries[0]["graph_id"] == "g"
        assert entries[0]["context_type"] == "_PydanticCtx"


# ---------------------------------------------------------------------------
# validate_context
# ---------------------------------------------------------------------------


class TestValidateContext:
    """Validation of a request context against the factory's declared type."""

    def test_valid_pydantic_context_passes(self) -> None:
        _FACTORY_CONTEXT_TYPES["g"] = _PydanticCtx
        validate_context({"name": "test", "value": 42}, "g")

    def test_valid_dataclass_context_passes(self) -> None:
        _FACTORY_CONTEXT_TYPES["g"] = _DataclassCtx
        validate_context({"name": "test", "value": 42}, "g")

    def test_none_context_is_skipped(self) -> None:
        _FACTORY_CONTEXT_TYPES["g"] = _PydanticCtx
        validate_context(None, "g")

    def test_graph_without_declared_type_accepts_anything(self) -> None:
        """Plain ServerRuntime declares no shape, so nothing is rejected."""
        _FACTORY_CONTEXT_TYPES["g"] = None
        validate_context({"anything": "goes"}, "g")

    def test_unregistered_graph_accepts_anything(self) -> None:
        validate_context({"anything": "goes"}, "unregistered")

    def test_a_server_side_failure_is_not_blamed_on_the_caller(self) -> None:
        """A validator that breaks for its own reasons must stay a 500.

        Converting it would tell the caller their context was invalid, and put
        the operational failure's message in the response body.
        """

        class _BrokenValidator(BaseModel):
            name: str

            @field_validator("name")
            @classmethod
            def _explode(cls, _value: str) -> str:
                raise RuntimeError("the credential service is down")

        _FACTORY_CONTEXT_TYPES["g"] = _BrokenValidator

        with pytest.raises(RuntimeError, match="credential service"):
            validate_context({"name": "test"}, "g")

    def test_a_validator_type_error_is_not_blamed_on_the_caller(self) -> None:
        """Pydantic leaves a validator's TypeError unwrapped: it is a bug in the validator, not bad input."""

        class _BuggyValidator(BaseModel):
            value: int

            @field_validator("value")
            @classmethod
            def _lower(cls, value: int) -> int:
                return str.lower(value)  # type: ignore[arg-type]  # the bug under test

        _FACTORY_CONTEXT_TYPES["g"] = _BuggyValidator

        with pytest.raises(TypeError, match="lower"):
            validate_context({"value": 1}, "g")

    def test_validation_leaves_the_context_untouched(self) -> None:
        """The validated context is what gets persisted and run, so a mutating validator must only see a copy."""

        class _LegacyCtx(BaseModel):
            value: int

            @model_validator(mode="before")
            @classmethod
            def _rename(cls, data: dict[str, Any]) -> dict[str, Any]:
                return {"value": data.pop("legacy")}

        _FACTORY_CONTEXT_TYPES["g"] = _LegacyCtx
        context = {"legacy": 3, "nested": {"kept": True}}

        validate_context(context, "g")

        assert context == {"legacy": 3, "nested": {"kept": True}}
        assert coerce_context(context, "g").value == 3

    def test_wrong_type_names_the_offending_field(self) -> None:
        _FACTORY_CONTEXT_TYPES["g"] = _PydanticCtx

        with pytest.raises(ContextValidationError) as exc_info:
            validate_context({"name": "test", "value": "abc"}, "g")

        assert exc_info.value.errors == [
            {
                "loc": ["context", "value"],
                "msg": "Input should be a valid integer, unable to parse string as an integer",
                "type": "int_parsing",
            }
        ]

    def test_missing_field_names_the_offending_field(self) -> None:
        _FACTORY_CONTEXT_TYPES["g"] = _PydanticCtx

        with pytest.raises(ContextValidationError) as exc_info:
            validate_context({"name": "test"}, "g")

        assert exc_info.value.errors == [{"loc": ["context", "value"], "msg": "Field required", "type": "missing"}]

    def test_extra_forbid_rejects_unexpected_key(self) -> None:
        """``extra="forbid"`` now rejects, where it used to drop the whole context."""
        _FACTORY_CONTEXT_TYPES["g"] = _StrictCtx

        with pytest.raises(ContextValidationError) as exc_info:
            validate_context({"name": "test", "surprise": 1}, "g")

        assert exc_info.value.errors == [
            {"loc": ["context", "surprise"], "msg": "Extra inputs are not permitted", "type": "extra_forbidden"}
        ]

    def test_a_dataclass_missing_field_is_rejected(self) -> None:
        _FACTORY_CONTEXT_TYPES["g"] = _DataclassCtx

        with pytest.raises(ContextValidationError) as exc_info:
            validate_context({"name": "test"}, "g")

        assert [e["loc"] for e in exc_info.value.errors] == [["context"]]
        assert "value" in exc_info.value.errors[0]["msg"]

    def test_a_dataclass_still_refuses_an_unexpected_field(self) -> None:
        _FACTORY_CONTEXT_TYPES["g"] = _DataclassCtx

        with pytest.raises(ContextValidationError) as exc_info:
            validate_context({"name": "test", "value": 1, "surprise": 2}, "g")

        assert [e["loc"] for e in exc_info.value.errors] == [["context"]]
        assert "surprise" in exc_info.value.errors[0]["msg"]

    def test_a_dataclass_with_a_kwargs_init_keeps_every_key(self) -> None:
        """The factory must get the object ``__init__`` builds, extras and all."""

        @dataclasses.dataclass(init=False)
        class _OpenCtx:
            value: int

            def __init__(self, value: int, **extra: Any) -> None:
                self.value = value
                self.extra = extra

        _FACTORY_CONTEXT_TYPES["g"] = _OpenCtx

        validate_context({"value": 1, "anything": 2}, "g")
        assert coerce_context({"value": 1, "anything": 2}, "g").extra == {"anything": 2}

    def test_a_dataclass_constructor_type_error_is_a_rejection(self) -> None:
        """A dataclass raises TypeError for arguments it refuses, so that is the caller's error."""

        @dataclasses.dataclass
        class _CheckedCtx:
            value: int

            def __post_init__(self) -> None:
                if not isinstance(self.value, int):
                    raise TypeError("value must be an int")

        _FACTORY_CONTEXT_TYPES["g"] = _CheckedCtx

        with pytest.raises(ContextValidationError) as exc_info:
            validate_context({"value": "abc"}, "g")

        assert exc_info.value.errors == [{"loc": ["context"], "msg": "value must be an int", "type": "value_error"}]

    def test_errors_do_not_echo_submitted_values(self) -> None:
        """The 422 body must not reflect the caller's own values back at them."""
        _FACTORY_CONTEXT_TYPES["g"] = _PydanticCtx

        with pytest.raises(ContextValidationError) as exc_info:
            validate_context({"name": "test", "value": "s3cr3t-value"}, "g")

        assert "s3cr3t-value" not in repr(exc_info.value.errors)

    def test_a_declared_type_with_no_construction_path_accepts_anything(self) -> None:
        """Neither a model nor a dataclass, so there is nothing to build.

        Guessing at a constructor would reject contexts the graph would have
        accepted, so the raw dict passes through as it did before.
        """

        class _Opaque:
            pass

        _FACTORY_CONTEXT_TYPES["g"] = _Opaque

        validate_context({"anything": "at all"}, "g")

    def test_an_errors_method_that_is_not_pydantics_is_never_called(self) -> None:
        """Only a real ValidationError takes the Pydantic branch."""

        class _HostileErrors(Exception):
            def errors(self) -> list[dict[str, Any]]:
                raise RuntimeError("not Pydantic's errors()")

        entries = _context_errors(_HostileErrors("rejected"))

        assert entries == [{"loc": ["context"], "msg": "rejected", "type": "value_error"}]


# ---------------------------------------------------------------------------
# restrict_to_declared_context
# ---------------------------------------------------------------------------

_SERVER_KEYS: dict[str, Any] = {"thread_id": "t-1", "assistant_id": "a-1"}


class TestRestrictToDeclaredContext:
    """Dropping server-set configurable keys a declared context type does not take."""

    def test_drops_keys_a_pydantic_model_does_not_declare(self) -> None:
        _FACTORY_CONTEXT_TYPES["g"] = _StrictCtx

        assert restrict_to_declared_context({"name": "x", **_SERVER_KEYS}, "g") == {"name": "x"}

    def test_drops_keys_a_dataclass_does_not_declare(self) -> None:
        _FACTORY_CONTEXT_TYPES["g"] = _DataclassCtx

        result = restrict_to_declared_context({"name": "x", "value": 1, **_SERVER_KEYS}, "g")

        assert result == {"name": "x", "value": 1}

    def test_keeps_a_field_by_its_alias_and_its_name(self) -> None:
        class _AliasedCtx(BaseModel):
            model_config = ConfigDict(populate_by_name=True)

            model_name: str = Field(alias="model")

        _FACTORY_CONTEXT_TYPES["g"] = _AliasedCtx

        assert restrict_to_declared_context({"model": "a", **_SERVER_KEYS}, "g") == {"model": "a"}
        assert restrict_to_declared_context({"model_name": "a", **_SERVER_KEYS}, "g") == {"model_name": "a"}

    def test_keeps_a_dataclass_init_var(self) -> None:
        @dataclasses.dataclass
        class _SeededCtx:
            value: int
            seed: dataclasses.InitVar[int]

            def __post_init__(self, seed: int) -> None:
                self.value += seed

        _FACTORY_CONTEXT_TYPES["g"] = _SeededCtx

        assert restrict_to_declared_context({"value": 1, "seed": 2, **_SERVER_KEYS}, "g") == {"value": 1, "seed": 2}

    def test_keeps_everything_for_a_type_that_takes_any_keyword(self) -> None:
        class _OpenCtx(BaseModel):
            model_config = ConfigDict(extra="allow")

            name: str

        _FACTORY_CONTEXT_TYPES["g"] = _OpenCtx
        context = {"name": "x", **_SERVER_KEYS}

        assert restrict_to_declared_context(context, "g") == context

    def test_keeps_everything_without_a_declared_type(self) -> None:
        _FACTORY_CONTEXT_TYPES["g"] = None
        context = {"anything": 1, **_SERVER_KEYS}

        assert restrict_to_declared_context(context, "g") == context
        assert restrict_to_declared_context(context, "unregistered") == context

    def test_keeps_everything_for_a_type_with_no_construction_path(self) -> None:
        class _Opaque:
            def __init__(self, a: int) -> None:
                self.a = a

        _FACTORY_CONTEXT_TYPES["g"] = _Opaque
        context = {"anything": 1, **_SERVER_KEYS}

        assert restrict_to_declared_context(context, "g") == context


# ---------------------------------------------------------------------------
# build_server_runtime — context support
# ---------------------------------------------------------------------------


class TestBuildServerRuntimeWithContext:
    """Test that build_server_runtime passes context to _ExecutionRuntime."""

    def test_execution_runtime_with_context(self) -> None:
        """Execution runtime should have context set."""
        ctx = {"key": "value"}
        runtime = build_server_runtime(
            access_context="threads.create_run",
            store=Mock(),
            user=Mock(),
            context=ctx,
        )

        assert isinstance(runtime, _ExecutionRuntime)
        assert runtime.context is ctx

    def test_execution_runtime_without_context(self) -> None:
        """Execution runtime without context → context is None."""
        runtime = build_server_runtime(
            access_context="threads.create_run",
            store=Mock(),
            user=Mock(),
        )

        assert isinstance(runtime, _ExecutionRuntime)
        assert runtime.context is None

    def test_read_runtime_ignores_context(self) -> None:
        """Read runtime should not have a context field."""
        runtime = build_server_runtime(
            access_context="threads.read",
            store=Mock(),
            user=Mock(),
            context={"key": "value"},
        )

        assert isinstance(runtime, _ReadRuntime)
        assert not hasattr(runtime, "context")


# ---------------------------------------------------------------------------
# classify_factory — context type registration
# ---------------------------------------------------------------------------


class TestClassifyFactoryContextType:
    """Test that classify_factory populates _FACTORY_CONTEXT_TYPES."""

    def test_parameterized_runtime_stores_type(self) -> None:
        """ServerRuntime[MyCtx] → stores MyCtx in _FACTORY_CONTEXT_TYPES."""

        class MyCtx:
            pass

        def make_graph(runtime: ServerRuntime[MyCtx]) -> None:
            pass

        classify_factory(make_graph, "typed_graph")

        assert "typed_graph" in _FACTORY_CONTEXT_TYPES
        assert _FACTORY_CONTEXT_TYPES["typed_graph"] is MyCtx

    def test_plain_runtime_stores_none(self) -> None:
        """Plain ServerRuntime → stores None in _FACTORY_CONTEXT_TYPES."""

        def make_graph(runtime: ServerRuntime) -> None:
            pass

        classify_factory(make_graph, "plain_graph")

        assert "plain_graph" in _FACTORY_CONTEXT_TYPES
        assert _FACTORY_CONTEXT_TYPES["plain_graph"] is None

    def test_config_only_factory_no_context_type(self) -> None:
        """Config-only factory → stores None context type."""

        def make_graph(config: dict) -> None:
            pass

        classify_factory(make_graph, "cfg_graph")

        assert "cfg_graph" in _FACTORY_CONTEXT_TYPES
        assert _FACTORY_CONTEXT_TYPES["cfg_graph"] is None

    def test_two_param_with_typed_runtime(self) -> None:
        """2-param factory with ServerRuntime[MyCtx] → stores MyCtx."""

        class MyCtx:
            pass

        def make_graph(config: dict, runtime: ServerRuntime[MyCtx]) -> None:
            pass

        classify_factory(make_graph, "both_graph")

        assert _FACTORY_CONTEXT_TYPES["both_graph"] is MyCtx
