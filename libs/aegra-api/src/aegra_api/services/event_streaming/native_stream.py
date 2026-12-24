"""Drive a run through LangGraph ``astream`` for Agent Protocol v2.

``astream(..., version="v2")`` yields ``StreamPart`` dicts. We convert those
into the protocol events the session already consumes: content-block
messages, subgraph lifecycle, and the values/updates/checkpoints/custom/tasks
channels. ``tasks`` parts also feed subgraph lifecycle.

The only message reshaping: ``messages`` events arrive as ``[event, metadata]``
tuples, so we unwrap element 0 into ``params.data`` and lift the metadata's
``run_id`` to ``params.data.run_id`` and ``langgraph_node`` to ``params.node``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any

from langchain_core.language_models._compat_bridge import chunks_to_events, message_to_events
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk

from aegra_api.core.serializers import GeneralSerializer
from aegra_api.models.runs import Durability

# Protocol channels the session consumes; tasks also feed subgraph lifecycle.
_STREAM_MODES: tuple[str, ...] = ("values", "updates", "messages", "custom", "checkpoints", "tasks")
# LangGraph attaches StreamMessagesHandlerV2 only when this private flag is set.
_STREAM_MESSAGES_V2_KEY = "__pregel_stream_messages_v2"
_INTERRUPT_KEYS = ("interrupt_before", "interrupt_after")
_FINISH_MESSAGE_EVENTS = frozenset({"content-block-finish", "message-finish"})
_SERIALIZER = GeneralSerializer()


def unwrap_message_event(data: Any) -> dict[str, Any] | None:
    """Return the content-block event dict from a ``messages`` payload.

    Message data is ``[event_dict, metadata]`` where the event dict carries
    the ``event`` discriminator (``message-start`` etc.). Accepts a bare
    event dict too. Returns ``None`` for anything not v2-message-shaped.
    """
    if isinstance(data, dict) and isinstance(data.get("event"), str):
        return data
    if isinstance(data, (list, tuple)) and len(data) == 2:
        head = data[0]
        if isinstance(head, dict) and isinstance(head.get("event"), str):
            return head
    return None


def _message_metadata(data: Any) -> Mapping[str, Any]:
    if isinstance(data, (list, tuple)) and len(data) == 2 and isinstance(data[1], Mapping):
        return data[1]
    return {}


def _with_message_routing(params: dict[str, Any], event: dict[str, Any], metadata: Mapping[str, Any]) -> dict[str, Any]:
    """``params`` with ``event`` as data, plus the run_id and node the SDK keys messages by.

    Without them a late delta from one model call lands in the next call's message.
    """
    routed: dict[str, Any] = {**params, "data": event}
    run_id = metadata.get("run_id")
    if run_id is not None and str(run_id):
        routed["data"] = {**event, "run_id": str(run_id)}
    node = metadata.get("langgraph_node")
    if isinstance(node, str) and node:
        routed["node"] = node
    return routed


def _protocol_event(method: str, data: Any, namespace: list[str], interrupts: Any = None) -> dict[str, Any]:
    params: dict[str, Any] = {"namespace": namespace, "data": data}
    if interrupts is not None:
        params["interrupts"] = interrupts
    return {"type": "event", "method": method, "params": params}


def _namespace_of(part: Mapping[str, Any]) -> list[str]:
    ns = part.get("ns") or ()
    return [str(segment) for segment in ns]


def _parse_ns_segment(segment: str) -> tuple[str, str | None]:
    name, sep, task_id = segment.partition(":")
    return name, task_id if sep else None


def _config_for_astream(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Copy *config*, pull interrupt kwargs out, and request content-block messages."""
    run_config = dict(config)
    interrupt_kwargs: dict[str, Any] = {}
    for key in _INTERRUPT_KEYS:
        value = run_config.pop(key, None)
        if value is None:
            continue
        interrupt_kwargs[key] = "*" if value == ["*"] else value
    configurable = dict(run_config.get("configurable") or {})
    configurable[_STREAM_MESSAGES_V2_KEY] = True
    run_config["configurable"] = configurable
    return run_config, interrupt_kwargs


def _message_payload(data: Any) -> Any:
    if isinstance(data, (list, tuple)) and len(data) == 2:
        return data[0]
    return data


def _as_event_dict(event: Mapping[str, Any]) -> dict[str, Any]:
    return dict(event)


def _jsonable(value: Any) -> Any:
    """Dump LangChain/LangGraph objects so in-memory and Redis brokers match."""
    return _SERIALIZER.serialize(value)


def _updated_nodes(data: Any) -> set[str]:
    if not isinstance(data, dict):
        return set()
    return {str(node) for node in data if node != "__interrupt__"}


class _ChunkMessageRuns:
    """Turn live ``AIMessageChunk`` tuples into content-block protocol events."""

    def __init__(self) -> None:
        self._chunks: dict[str, list[AIMessageChunk]] = {}
        self._emitted: dict[str, int] = {}
        self._message_ids: dict[str, str | None] = {}
        self._seen_ids: set[str] = set()

    def feed(self, run_id: str, chunk: AIMessageChunk) -> list[dict[str, Any]]:
        self._chunks.setdefault(run_id, []).append(chunk)
        if chunk.id:
            self._message_ids[run_id] = chunk.id
            self._seen_ids.add(chunk.id)
        live = [
            _as_event_dict(event)
            for event in self._events_for(run_id)
            if event.get("event") not in _FINISH_MESSAGE_EVENTS
        ]
        already = self._emitted.get(run_id, 0)
        self._emitted[run_id] = len(live)
        return live[already:]

    def finish(self, run_id: str) -> list[dict[str, Any]]:
        if run_id not in self._chunks:
            return []
        events = [_as_event_dict(event) for event in self._events_for(run_id)]
        already = self._emitted.get(run_id, 0)
        self._drop(run_id)
        return events[already:]

    def open_run_ids(self) -> list[str]:
        return list(self._chunks)

    def saw_message_id(self, message_id: str | None) -> bool:
        return bool(message_id) and message_id in self._seen_ids

    def run_id_for_message(self, message_id: str | None) -> str | None:
        if not message_id:
            return None
        for run_id, stored_id in self._message_ids.items():
            if stored_id == message_id:
                return run_id
        return None

    def _events_for(self, run_id: str) -> Iterator[Any]:
        chunks = (ChatGenerationChunk(message=chunk) for chunk in self._chunks[run_id])
        return chunks_to_events(chunks, message_id=self._message_ids.get(run_id))

    def _drop(self, run_id: str) -> None:
        self._chunks.pop(run_id, None)
        self._emitted.pop(run_id, None)
        self._message_ids.pop(run_id, None)


class _SubgraphLifecycle:
    """Synthesize subgraph lifecycle events from ``tasks`` stream parts."""

    def __init__(self) -> None:
        self._seen: set[tuple[str, ...]] = set()
        self._open: dict[tuple[str, ...], str] = {}
        # Pregel task_id -> triggering LLM tool_call_id, harvested from task input.
        self._pending_tool_calls: dict[str, str] = {}

    def observe(self, namespace: list[str], data: Any) -> list[dict[str, Any]]:
        if not isinstance(data, dict):
            return []
        ns = tuple(namespace)
        if "result" in data or "error" in data or data.get("interrupts"):
            return self._close_children(ns, data)
        self._record_pending_tool_calls(data)
        return self._open_namespace(ns, data)

    def finish(self) -> list[dict[str, Any]]:
        events = [self._lifecycle("completed", ns) for ns in list(self._open)]
        self._open.clear()
        return events

    def _record_pending_tool_calls(self, data: dict[str, Any]) -> None:
        task_id = data.get("id")
        if not isinstance(task_id, str):
            return
        payload = data.get("input")
        tool_call_id: str | None = None
        if isinstance(payload, dict) and isinstance(payload.get("tool_call"), dict):
            candidate = payload["tool_call"].get("id")
            if isinstance(candidate, str):
                tool_call_id = candidate
        elif isinstance(payload, list):
            for tool_call in payload:
                if isinstance(tool_call, dict) and isinstance(tool_call.get("id"), str):
                    tool_call_id = tool_call["id"]
                    break
        if tool_call_id is not None:
            self._pending_tool_calls[task_id] = tool_call_id

    def _open_namespace(self, ns: tuple[str, ...], data: dict[str, Any]) -> list[dict[str, Any]]:
        if not ns or ns in self._seen:
            return []
        parsed_name, trigger_call_id = _parse_ns_segment(ns[-1])
        if trigger_call_id is None:
            return []
        raw_metadata = data.get("metadata")
        metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
        agent_name = metadata.get("lc_agent_name")
        graph_name = agent_name if isinstance(agent_name, str) and agent_name else parsed_name
        self._seen.add(ns)
        self._open[ns] = trigger_call_id
        payload: dict[str, Any] = {"event": "started", "namespace": list(ns), "trigger_call_id": trigger_call_id}
        if graph_name:
            payload["graph_name"] = graph_name
        if isinstance(agent_name, str) and agent_name:
            tool_call_id = self._pending_tool_calls.get(trigger_call_id)
            if tool_call_id:
                payload["cause"] = {"type": "toolCall", "tool_call_id": tool_call_id}
        return [_protocol_event("lifecycle", payload, [])]

    def _close_children(self, ns: tuple[str, ...], data: dict[str, Any]) -> list[dict[str, Any]]:
        result_id = data.get("id")
        if not isinstance(result_id, str):
            return []
        events: list[dict[str, Any]] = []
        for child_ns, parent_task_id in list(self._open.items()):
            if child_ns[:-1] != ns or parent_task_id != result_id:
                continue
            events.append(self._terminal(child_ns, data))
            del self._open[child_ns]
        return events

    def _terminal(self, ns: tuple[str, ...], data: dict[str, Any]) -> dict[str, Any]:
        if data.get("interrupts"):
            return self._lifecycle("interrupted", ns)
        error = data.get("error")
        if error:
            return self._lifecycle("failed", ns, error=str(error))
        return self._lifecycle("completed", ns)

    def _lifecycle(self, event: str, ns: tuple[str, ...], *, error: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"event": event, "namespace": list(ns)}
        if error is not None:
            payload["error"] = error
        return _protocol_event("lifecycle", payload, [])


def _message_events(
    data: Any,
    metadata: Mapping[str, Any],
    chunk_runs: _ChunkMessageRuns,
) -> list[dict[str, Any]]:
    """Content-block events for one messages part, or ``[]`` to drop it."""
    unwrapped = unwrap_message_event(data)
    if unwrapped is not None:
        return [unwrapped]

    payload = _message_payload(data)
    run_id = str(metadata.get("run_id") or "")
    if isinstance(payload, AIMessageChunk):
        key = run_id or (payload.id or "")
        return chunk_runs.feed(key, payload) if key else []
    if isinstance(payload, BaseMessage):
        if chunk_runs.saw_message_id(payload.id):
            return []
        return [_as_event_dict(event) for event in message_to_events(payload, message_id=payload.id)]
    return []


def _matching_chunk_runs(
    chunk_meta: dict[str, tuple[list[str], Mapping[str, Any]]],
    *,
    namespace: list[str],
    nodes: set[str],
) -> list[str]:
    matched: list[str] = []
    for run_id, (msg_namespace, meta) in chunk_meta.items():
        node = meta.get("langgraph_node")
        if msg_namespace == namespace and isinstance(node, str) and node in nodes:
            matched.append(run_id)
    return matched


def _emit_finished_chunks(
    chunk_runs: _ChunkMessageRuns,
    chunk_meta: dict[str, tuple[list[str], Mapping[str, Any]]],
    run_ids: list[str],
    *,
    fallback_namespace: list[str],
) -> Iterator[tuple[str, dict[str, Any]]]:
    for run_id in run_ids:
        events = chunk_runs.finish(run_id)
        msg_namespace, meta = chunk_meta.pop(run_id, (fallback_namespace, {}))
        for event in events:
            params = _with_message_routing({"namespace": msg_namespace, "data": event}, event, meta)
            yield "messages", {"type": "event", "method": "messages", "params": params}


async def stream_protocol_events(
    *,
    graph: Any,
    input_data: Any,
    config: dict[str, Any],
    context: dict[str, Any] | None = None,
    durability: Durability | None = None,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Yield ``(method, protocol_event)`` pairs from an ``astream`` v2 run.

    Each pair goes into the broker as one raw event; the session re-envelopes
    it. A message event we can't reconstruct is dropped rather than forwarded
    malformed.
    """
    run_config, interrupt_kwargs = _config_for_astream(config)
    durability_kwargs: dict[str, Durability] = {"durability": durability} if durability is not None else {}
    chunk_runs = _ChunkMessageRuns()
    lifecycle = _SubgraphLifecycle()
    chunk_meta: dict[str, tuple[list[str], Mapping[str, Any]]] = {}

    async for part in graph.astream(
        input_data,
        run_config,
        context=context,
        stream_mode=list(_STREAM_MODES),
        subgraphs=True,
        version="v2",
        **interrupt_kwargs,
        **durability_kwargs,
    ):
        if not isinstance(part, Mapping):
            continue
        method = part.get("type")
        if not isinstance(method, str):
            continue
        namespace = _namespace_of(part)
        data = part.get("data")

        if method == "messages":
            metadata = _message_metadata(data)
            payload = _message_payload(data)
            run_id = str(metadata.get("run_id") or "")
            if isinstance(payload, AIMessageChunk) and run_id:
                chunk_meta[run_id] = (namespace, metadata)
            elif isinstance(payload, BaseMessage) and not isinstance(payload, AIMessageChunk):
                finish_id = run_id or chunk_runs.run_id_for_message(payload.id) or ""
                if finish_id:
                    for finished in _emit_finished_chunks(
                        chunk_runs, chunk_meta, [finish_id], fallback_namespace=namespace
                    ):
                        yield finished
            events = _message_events(data, metadata, chunk_runs)
            for event in events:
                params = _with_message_routing(
                    {"namespace": namespace, "data": event},
                    event,
                    metadata,
                )
                yield "messages", {"type": "event", "method": "messages", "params": params}
            continue

        if method == "updates":
            for finished in _emit_finished_chunks(
                chunk_runs,
                chunk_meta,
                _matching_chunk_runs(chunk_meta, namespace=namespace, nodes=_updated_nodes(data)),
                fallback_namespace=namespace,
            ):
                yield finished

        if method == "tasks":
            if isinstance(data, dict) and ("result" in data or "error" in data or data.get("interrupts")):
                node = data.get("name")
                nodes = {node} if isinstance(node, str) and node else set()
                for finished in _emit_finished_chunks(
                    chunk_runs,
                    chunk_meta,
                    _matching_chunk_runs(chunk_meta, namespace=namespace, nodes=nodes),
                    fallback_namespace=namespace,
                ):
                    yield finished
            for event in lifecycle.observe(namespace, data):
                yield "lifecycle", event
            yield "tasks", _protocol_event("tasks", _jsonable(data), namespace)
            continue

        interrupts = part.get("interrupts") if method == "values" else None
        yield (
            method,
            _protocol_event(
                method,
                _jsonable(data),
                namespace,
                _jsonable(interrupts) if interrupts is not None else None,
            ),
        )

    for finished in _emit_finished_chunks(chunk_runs, chunk_meta, chunk_runs.open_run_ids(), fallback_namespace=[]):
        yield finished
    chunk_meta.clear()
    for event in lifecycle.finish():
        yield "lifecycle", event


# Existing callers still import the old name.
stream_native_v3_events = stream_protocol_events
