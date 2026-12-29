"""Thread-scoped session that forwards a thread's native v3 events as v2 events.

A v2 stream is scoped to a *thread*, not a run (matching the LangGraph SDK):
the client opens the stream, issues ``run.start``, and the events of whatever
run(s) execute on the thread flow through. The run's broker already holds
native protocol events (the v3 producer wrote them) as ``(method, event)``
pairs, plus a terminal ``("end"|"error", payload)``. The session re-envelopes
each under one thread-monotonic ``seq``: it restamps seq/event_id, filters by
channel, splits interrupts onto the ``input`` channel, normalizes state
message payloads, and derives the terminal lifecycle event.

``seq`` is the reconnect cursor: a client resends the last ``seq`` it saw as
``since`` and the session verifies the replayed prefix before skipping it.
``event_id`` stays stable when the available history changes and must be replayed.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from hashlib import blake2s
from typing import Any

from aegra_api.models.enums import TERMINAL_RUN_STATUSES
from aegra_api.services.broker import broker_manager
from aegra_api.services.event_streaming.channels import is_supported_channel
from aegra_api.services.event_streaming.namespaces import NamespacePrefixes
from aegra_api.services.event_streaming.normalizers import (
    lifecycle_status,
    normalize_input_requested,
    normalize_state_payload,
    normalize_updates,
    strip_interrupts,
)
from aegra_api.services.event_streaming.protocol import build_event

__all__ = ["RunLister", "ThreadEventSession", "validate_channels"]

# Grace window covering the SDK gap between stream open and run.start landing.
_IDLE_GRACE_SECONDS = 30.0
_POLL_INTERVAL_SECONDS = 0.25

# A version bit, 24 position bits and 27 fingerprint bits fit in an SDK-safe integer.
_CURSOR_VERSION = 1 << 51
_CURSOR_POSITION_UNIT = 1 << 27
_CURSOR_POSITION_LIMIT = _CURSOR_VERSION // _CURSOR_POSITION_UNIT
_MAX_RESUME_BUFFER = 10_000

# Async callable returning the thread's (run_id, status, graph_name) rows,
# oldest first. Status backstops runs whose broker events expired (see
# _drain_run); graph_name feeds the run's root lifecycle events.
RunLister = Callable[[], Awaitable[list[tuple[str, str | None, str | None]]]]

# A projected channel event: (wire method, params.data, namespace).
_ChannelEvent = tuple[str, dict[str, Any], list[str]]


class _RestartReplay(Exception):
    """A changed prefix must be read again because it exceeded the resume buffer."""


class ThreadEventSession:
    """Forwards native v3 events for all runs on a thread, filtered to channels."""

    def __init__(
        self,
        thread_id: str,
        *,
        channels: set[str],
        list_run_ids: RunLister,
        since: int | None = None,
        namespaces: list[list[str]] | None = None,
        depth: int | None = None,
        idle_grace_seconds: float = _IDLE_GRACE_SECONDS,
    ) -> None:
        self._thread_id = thread_id
        self._channels = channels
        self._list_run_ids = list_run_ids
        # Old position-only cursors cannot prove that the replay prefix is still intact.
        self._since = since if since is not None and _CURSOR_VERSION <= since < 2 * _CURSOR_VERSION else None
        self._resume_position = (self._since - _CURSOR_VERSION) // _CURSOR_POSITION_UNIT if self._since else 0
        self._resume_buffer: list[dict[str, Any]] = []
        self._resume_overflow = False
        self._fingerprint = blake2s(digest_size=4)
        self._position = 0
        self._namespaces = NamespacePrefixes(namespaces) if namespaces else None
        self._depth = depth
        self._idle_grace = idle_grace_seconds
        self._seq = 0
        self._drained: set[str] = set()
        # One input.requested per interrupt per session — the same interrupt can
        # surface via updates (__interrupt__ node) AND the next values snapshot.
        self._sent_interrupts: set[str] = set()
        # Per-run lifecycle bookkeeping, reset by _drain_run: the run's root
        # graph name and the subgraph namespaces still open (started, no
        # completed/failed yet) so the terminal can cascade-close them.
        self._current_graph: str | None = None
        self._open_namespaces: dict[str, list[str]] = {}

    @property
    def applied_through_seq(self) -> int:
        """The highest seq assigned so far (the SDK's initial cursor)."""
        return self._seq

    async def stream(self) -> AsyncIterator[dict[str, Any]]:
        """Yield v2 envelopes for the thread's runs until they finish + idle.

        The stream stays open across the gap between runs so a HITL resume
        (``input.respond`` starts a fresh run on the same thread) is delivered
        on the same SSE connection the SDK holds open. An interrupted run keeps
        the full grace window; a terminal run still waits one grace window so a
        same-thread follow-up run is not dropped, but never blocks forever.
        """
        try:
            async for envelope in self._stream():
                yield envelope
        except _RestartReplay:
            self._position = self._seq = 0
            self._fingerprint = blake2s(digest_size=4)
            self._drained.clear()
            async for envelope in self._stream():
                yield envelope

    async def _stream(self) -> AsyncIterator[dict[str, Any]]:
        idle_deadline: float | None = None
        loop = asyncio.get_running_loop()

        while True:
            progressed = False
            for run_id, run_status, graph_name in await self._fresh_runs():
                async for envelope in self._drain_run(run_id, run_status, graph_name):
                    progressed = True
                    yield envelope
                self._drained.add(run_id)

            for envelope in self._finish_resume():
                progressed = True
                yield envelope
            if progressed:
                idle_deadline = None
                continue

            now = loop.time()
            if idle_deadline is None:
                idle_deadline = now + self._idle_grace
            elif now >= idle_deadline:
                return
            await asyncio.sleep(_POLL_INTERVAL_SECONDS)

    async def _fresh_runs(self) -> list[tuple[str, str | None, str | None]]:
        return [row for row in await self._list_run_ids() if row[0] not in self._drained]

    async def _drain_run(
        self, run_id: str, run_status: str | None, graph_name: str | None
    ) -> AsyncIterator[dict[str, Any]]:
        """Replay then tail one run's broker, re-enveloping each native event.

        Each run's lifecycle tree is self-contained on the stream: a root
        ``running`` seed opens it, per-subgraph events flow through, and the
        terminal closes any still-open subgraph namespaces before the root
        status (a cancel mid-subgraph otherwise leaves them started forever).

        The persisted run status backstops runs whose broker events expired
        (replay TTL / cleanup): without it, ``aiter`` on a recreated empty
        broker waits forever for an end event nobody will publish — wedging
        the whole thread stream on its first historical run. A terminal run
        with no surviving events drains silently; one whose events survived
        but whose end frame was lost gets a synthesized terminal.
        """
        broker = broker_manager.get_or_create_broker(run_id)
        seen: set[str] = set()
        self._sent_interrupts = set()
        self._current_graph = graph_name
        self._open_namespaces = {}

        replayed = await broker.replay(None)
        if run_status in TERMINAL_RUN_STATUSES and not replayed:
            return

        for envelope in self._emit([("lifecycle", self._root_lifecycle("running"), [])], f"{run_id}:running"):
            yield envelope

        for event_id, raw_event in replayed:
            seen.add(event_id)
            for envelope in self._project(event_id, raw_event):
                yield envelope
            if _is_terminal(raw_event):
                return

        if run_status in TERMINAL_RUN_STATUSES:
            for envelope in self._project(f"{run_id}:status-end", ("end", {"status": run_status})):
                yield envelope
            return

        # We reached live data before finding the anchor in replay.
        for envelope in self._finish_resume():
            yield envelope
        async for event_id, raw_event in broker.aiter():
            if event_id in seen:
                continue
            for envelope in self._project(event_id, raw_event):
                yield envelope
            if _is_terminal(raw_event):
                return

    def _project(self, event_id: str, raw_event: Any) -> list[dict[str, Any]]:
        """Re-envelope one raw broker event into filtered, seq'd envelopes."""
        method, payload = _unwrap(raw_event)
        if method is None:
            return []
        return self._emit(self._channel_events(method, payload), event_id, node=_source_node(payload))

    def _emit(
        self, channel_events: list[_ChannelEvent], event_id: str, *, node: str | None = None
    ) -> list[dict[str, Any]]:
        """Filter + seq a batch of channel events into wire envelopes.

        ``node`` is the graph node that produced the source event; every event
        projected from it carries the same node.
        """
        envelopes: list[dict[str, Any]] = []
        for index, (channel, data, namespace) in enumerate(channel_events):
            wire_id = f"{event_id}:{index}"
            self._advance_cursor(wire_id)
            if self._wants(channel, data) and self._wants_namespace(namespace):
                envelope = build_event(channel, data, namespace=namespace, seq=self._seq, event_id=wire_id, node=node)
                if self._since is None:
                    envelopes.append(envelope)
                elif not self._resume_overflow:
                    if len(self._resume_buffer) == _MAX_RESUME_BUFFER:
                        self._resume_buffer.clear()
                        self._resume_overflow = True
                    else:
                        self._resume_buffer.append(envelope)

            if self._since is not None and self._position >= self._resume_position:
                envelopes.extend(self._finish_resume(matched=self._seq == self._since))
        return envelopes

    def _advance_cursor(self, event_id: str) -> None:
        # Include filtered events so every subscription sees the same cursor for a given event.
        self._position += 1
        encoded = event_id.encode()
        self._fingerprint.update(len(encoded).to_bytes(4, "big"))
        self._fingerprint.update(encoded)
        if self._position < _CURSOR_POSITION_LIMIT:
            fingerprint = int.from_bytes(self._fingerprint.digest(), "big") % _CURSOR_POSITION_UNIT
            self._seq = _CURSOR_VERSION + self._position * _CURSOR_POSITION_UNIT + fingerprint
        else:
            # For exceptionally long histories, keep streaming with JS-safe seqs and replay on resume.
            self._seq = 2 * _CURSOR_VERSION + self._position - _CURSOR_POSITION_LIMIT

    def _finish_resume(self, *, matched: bool = False) -> list[dict[str, Any]]:
        self._since = None
        buffered, self._resume_buffer = self._resume_buffer, []
        overflow, self._resume_overflow = self._resume_overflow, False
        if overflow and not matched:
            raise _RestartReplay
        return [] if matched else buffered

    def _channel_events(self, method: str, payload: Any) -> list[_ChannelEvent]:
        """Map one raw broker event to zero or more (channel, data, namespace)."""
        if method in ("end", "error"):
            return self._lifecycle(method, payload)

        # Native producer events: payload is a ProtocolEvent dict.
        params = payload.get("params", {}) if isinstance(payload, dict) else {}
        data = params.get("data")
        namespace = params.get("namespace") or []

        if method == "values":
            return self._values_events(data, params.get("interrupts"), namespace)
        if method == "updates":
            return self._updates_events(data, namespace)
        if method == "lifecycle":
            return self._native_lifecycle_events(data, namespace)
        if method == "custom" or method.startswith("custom:"):
            return _custom_events(method, data, namespace)
        return [(method, data if isinstance(data, dict) else {"value": data}, namespace)]

    def _values_events(self, data: Any, interrupts: Any, namespace: list[str]) -> list[_ChannelEvent]:
        """Split interrupts onto the input channel; forward cleaned, normalized values."""
        requests, cleaned = strip_interrupts(data)
        if isinstance(interrupts, (list, tuple)) and interrupts:
            requests = _dedupe_requests(requests + normalize_input_requested(_coerce_interrupts(interrupts)))
        events = self._input_request_events(requests, namespace)
        if _has_state(cleaned):
            events.append(("values", normalize_state_payload(cleaned), namespace))
        return events

    def _updates_events(self, data: Any, namespace: list[str]) -> list[_ChannelEvent]:
        """Forward updates, splitting any embedded interrupt onto the input channel.

        v3 emits updates as raw ``{node: values}``; an interrupt arrives as the
        ``__interrupt__`` node whose values are the interrupt array. A sibling
        node's update in the same chunk (parallel branches) must still forward,
        and an interrupt nested inside a node's values must still surface.
        """
        events: list[_ChannelEvent] = []
        if isinstance(data, dict) and "__interrupt__" in data:
            events.extend(self._input_request_events(normalize_input_requested(data["__interrupt__"]), namespace))
            data = {key: value for key, value in data.items() if key != "__interrupt__"}
            if not data:
                return events
        if isinstance(data, dict):
            for node_values in data.values():
                if isinstance(node_values, dict) and "__interrupt__" in node_values:
                    events.extend(
                        self._input_request_events(normalize_input_requested(node_values["__interrupt__"]), namespace)
                    )
        normalized = normalize_updates(data)
        normalized["values"] = normalize_state_payload(normalized["values"])
        events.append(("updates", normalized, namespace))
        return events

    def _input_request_events(self, requests: list[dict[str, Any]], namespace: list[str]) -> list[_ChannelEvent]:
        """input.requested events for *requests*, at most once per interrupt id."""
        events: list[_ChannelEvent] = []
        for request in requests:
            interrupt_id = request.get("interrupt_id")
            if isinstance(interrupt_id, str):
                if interrupt_id in self._sent_interrupts:
                    continue
                self._sent_interrupts.add(interrupt_id)
            events.append(("input.requested", request, namespace))
        return events

    def _native_lifecycle_events(self, data: Any, namespace: list[str]) -> list[_ChannelEvent]:
        """Forward a per-subgraph lifecycle event from the native producer.

        The producer's ``LifecycleTransformer`` emits one flat lifecycle stream
        at the root scope (``params.namespace == []``) while the announced
        subgraph identity lives in ``data.namespace``. Promote that deeper
        namespace onto the wire so ``started``/``completed``/``failed`` land on
        the subgraph, not the root. Root-scoped lifecycle is owned by the
        terminal ``_lifecycle`` (it resolves interrupt/failure), so drop it here.
        """
        if not isinstance(data, dict) or not isinstance(data.get("event"), str):
            return [("lifecycle", data if isinstance(data, dict) else {"value": data}, namespace)]

        data_ns = data.get("namespace")
        if isinstance(data_ns, list) and all(isinstance(seg, str) for seg in data_ns) and len(data_ns) > len(namespace):
            namespace = list(data_ns)

        if not namespace:
            return []

        event = data["event"]
        key = "\0".join(namespace)
        if event == "started":
            self._open_namespaces[key] = list(namespace)
        elif event in ("completed", "failed"):
            self._open_namespaces.pop(key, None)

        forwarded: dict[str, Any] = {"event": event}
        for field in ("graph_name", "trigger_call_id", "error", "cause"):
            if field in data:
                forwarded[field] = data[field]
        return [("lifecycle", forwarded, namespace)]

    def _lifecycle(self, method: str, payload: Any) -> list[_ChannelEvent]:
        """Build the run's terminal lifecycle from a terminal broker payload.

        Cascade-closes any still-open subgraph namespaces (deepest first) before
        the root status — a cancel or crash mid-subgraph never sends the
        producer's ``completed``, and clients must not see subgraphs stuck in
        ``started`` after the run ended.

        The ``error`` broker event carries ``{error, message}`` with no status —
        it is terminal and drains the run before the trailing ``end`` event, so
        the failed status comes from the method, not a status key.
        """
        status = payload.get("status") if isinstance(payload, dict) else None
        if method == "error":
            status = "error"

        events: list[_ChannelEvent] = []
        for namespace in sorted(self._open_namespaces.values(), key=_namespace_depth, reverse=True):
            events.append(("lifecycle", {"event": "completed"}, namespace))
        self._open_namespaces = {}

        data = self._root_lifecycle(lifecycle_status(status or ""))
        if isinstance(payload, dict) and (message := payload.get("message")):
            data["error"] = message
        events.append(("lifecycle", data, []))
        return events

    def _root_lifecycle(self, status: str) -> dict[str, Any]:
        """Root-namespace lifecycle data, carrying the run's graph name when known."""
        data: dict[str, Any] = {"event": status}
        if self._current_graph:
            data["graph_name"] = self._current_graph
        return data

    def _wants(self, channel: str, data: dict[str, Any] | None = None) -> bool:
        """True if the client subscribed to this channel.

        The ``input.requested`` wire method maps to the ``input`` channel.
        Custom events: a plain ``custom`` subscription receives everything; a
        ``custom:<name>`` subscription receives only events whose ``data.name``
        matches.
        """
        if channel == "input.requested":
            return "input" in self._channels
        if channel == "custom":
            if "custom" in self._channels:
                return True
            name = data.get("name") if isinstance(data, dict) else None
            return isinstance(name, str) and f"custom:{name}" in self._channels
        return channel in self._channels

    def _wants_namespace(self, namespace: list[str]) -> bool:
        """True if the event's namespace passes the subgraph and depth filters.

        Thread-level events (empty namespace) always pass — lifecycle and other
        terminal signals are not subgraph-scoped. ``namespaces`` is a prefix
        include-list; ``depth`` caps subgraph nesting.
        """
        if not namespace:
            return True
        if self._depth is not None and len(namespace) > self._depth:
            return False
        if self._namespaces is None:
            return True
        return self._namespaces.matches(namespace)


def _namespace_depth(namespace: list[str]) -> int:
    return len(namespace)


def _custom_events(method: str, data: Any, namespace: list[str]) -> list[_ChannelEvent]:
    """Wrap a custom payload in the wire CustomEvent shape: ``{name?, payload}``.

    Named user stream channels arrive as ``custom:<name>`` source methods; the
    wire method is always ``custom`` with the name inside the data.
    """
    wrapped: dict[str, Any] = {"payload": data}
    if method.startswith("custom:"):
        wrapped = {"name": method[len("custom:") :], "payload": data}
    return [("custom", wrapped, namespace)]


def _is_terminal(raw_event: Any) -> bool:
    """True for a run's final ``end`` / ``error`` broker event."""
    method, _ = _unwrap(raw_event)
    return method in ("end", "error")


def _unwrap(raw_event: Any) -> tuple[str | None, Any]:
    """Pull ``(method, payload)`` out of a broker event; ``(None, None)`` if unknown."""
    if isinstance(raw_event, (tuple, list)) and len(raw_event) == 2:
        return raw_event[0], raw_event[1]
    return None, None


def _source_node(payload: Any) -> str | None:
    """``params.node`` of a native producer event; ``None`` for terminal payloads or when unset."""
    params = payload.get("params") if isinstance(payload, dict) else None
    node = params.get("node") if isinstance(params, dict) else None
    return node if isinstance(node, str) and node else None


def _has_state(value: Any) -> bool:
    """True if a values/updates payload carries forwardable state."""
    if isinstance(value, dict):
        return bool(value)
    return value is not None


def _coerce_interrupts(interrupts: Any) -> list[dict[str, Any]]:
    """Coerce native Interrupt objects/dicts into ``{id, value}`` entries."""
    out: list[dict[str, Any]] = []
    for item in interrupts:
        if isinstance(item, dict):
            out.append(item)
            continue
        interrupt_id = getattr(item, "id", None)
        if isinstance(interrupt_id, str):
            out.append({"id": interrupt_id, "value": getattr(item, "value", None)})
    return out


def _dedupe_requests(requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop duplicate input requests by interrupt_id, preserving order."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for request in requests:
        interrupt_id = request.get("interrupt_id")
        if interrupt_id in seen:
            continue
        if isinstance(interrupt_id, str):
            seen.add(interrupt_id)
        out.append(request)
    return out


def validate_channels(channels: Any) -> tuple[set[str], list[str]]:
    """Split a requested channel list into (valid set, invalid names)."""
    if not isinstance(channels, list) or not channels:
        return set(), ["channels must be a non-empty array"]
    valid: set[str] = set()
    invalid: list[str] = []
    for channel in channels:
        if isinstance(channel, str) and is_supported_channel(channel):
            valid.add(channel)
        else:
            invalid.append(str(channel))
    return valid, invalid
