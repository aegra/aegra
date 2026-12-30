"""Thread stream: every run on a thread, as ``GET /threads/{thread_id}/stream`` serves it.

The LangGraph Agent Server lets a client follow a whole thread on one SSE
connection, so a run another tab or device starts shows up as it streams. This
module serves that endpoint the way langgraph-api does: there is no separate
lifecycle channel. The stream polls the thread's runs, reads each run's broker
(replay buffer, then live tail), and filters the events by stream mode:

* ``run_modes`` (the default): every run event.
* ``lifecycle``: a run's ``metadata`` start event (``{run_id, attempt}``), its
  ``interrupts`` event (``{run_id, answered}``) and the ``metadata`` event
  ``{status: "run_done", run_id}`` that replaces the run's terminal ``end``.
* ``state_update``: ``{state, thread_id}`` after ``POST /threads/{id}/state``.

SSE ids are integers that order events across the thread's runs, using the
scheme of the v2 thread stream fix in #754: a run's events number up from the
run's ``created_at`` in microseconds, 16 slots per broker event, so the same
event has the same id on every connection and a client can resume with
``Last-Event-ID``. ``state_update`` events are live only and carry no id, so
they never move a client's cursor past run events still to come.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, NamedTuple, get_args
from urllib.parse import quote

import anyio
import structlog
from sqlalchemy.exc import SQLAlchemyError

from aegra_api.core.sse import format_sse_message
from aegra_api.models.enums import TERMINAL_RUN_STATUSES
from aegra_api.services.base_broker import BaseRunBroker
from aegra_api.services.broker import broker_manager
from aegra_api.services.event_converter import EventConverter
from aegra_api.utils import extract_event_sequence, generate_event_id

logger = structlog.getLogger(__name__)

__all__ = [
    "THREAD_STREAM_MODES",
    "ThreadStream",
    "ThreadStreamMode",
    "ThreadStreamRun",
    "ThreadStreamRunLister",
    "publish_state_update",
    "thread_broker_key",
]

ThreadStreamMode = Literal["lifecycle", "run_modes", "state_update"]
THREAD_STREAM_MODES: tuple[str, ...] = get_args(ThreadStreamMode)


class ThreadStreamRun(NamedTuple):
    run_id: str
    status: str | None
    created_at: datetime | None
    updated_at: datetime | None


# Async callable returning the thread's runs created at or after the given time
# (all runs for None) plus the runs with the given ids, oldest first.
ThreadStreamRunLister = Callable[[datetime | None, Collection[str]], Awaitable[list[ThreadStreamRun]]]

_POLL_INTERVAL_SECONDS = 0.25
_POLL_RETRY_MAX_SECONDS = 5.0
# How long a finished run's last events may still arrive: the executor saves the final status
# before it publishes ``error`` and ``end``, and a run the lease reaper fails never gets an end.
_END_GRACE_SECONDS = 1.0
_SEQ_SLOTS_PER_EVENT = 16
# ``run_done`` takes the second slot of its event, so a cursor tells that its run was read to the end.
_RUN_DONE_SLOT = 1
# Runs are stamped by the instance that creates them, so a newer run can carry an older time.
_CLOCK_SKEW = timedelta(seconds=10)
# Redis counts an event twice (id allocation and buffer write), the in-memory broker once.
_MAX_ORDINAL_STEP = 2
# Broker ordinals at or above this are allocate_event_id's epoch-ms fallback
# (Redis INCR failed), not positions in the run.
_FALLBACK_ORDINAL_FLOOR = 10**12
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


# Open streams per thread channel on this process; the channel's broker goes with the last one,
# so the registry doesn't keep an entry for every thread ever updated.
_thread_channel_followers: dict[str, int] = {}


# Polls in progress; the event loop itself keeps only weak references to tasks.
_listings: set[asyncio.Future[list[ThreadStreamRun]]] = set()


def _finish_listing(listing: asyncio.Future[list[ThreadStreamRun]]) -> None:
    _listings.discard(listing)
    if not listing.cancelled():
        listing.exception()  # retrieved here, so a poll that fails after a disconnect doesn't log as lost


def thread_broker_key(thread_id: str, user_id: str) -> str:
    """Broker key of the thread-level channel that carries ``state_update`` events.

    The owner is part of the key: a deleted thread's id can be created again by
    another user, whose state must not reach streams still open from before.
    """
    return f"thread:{quote(user_id, safe='')}:{thread_id}"


async def publish_state_update(thread_id: str, state: dict[str, Any], *, user_id: str) -> None:
    """Send a ``state_update`` to the owner's open streams on the thread.

    Live only (``resumable=False``): the thread channel never finishes, so a
    stored event would stay in the in-memory backend for good.
    """
    key = thread_broker_key(thread_id, user_id)
    made_here = broker_manager.get_broker(key) is None
    broker = broker_manager.get_or_create_broker(key)
    event_id = generate_event_id(key, time.time_ns() // 1000)
    try:
        await broker.put(event_id, ("state_update", {"state": state, "thread_id": thread_id}), resumable=False)
    finally:
        if made_here and not _thread_channel_followers.get(key):
            broker_manager.remove_broker(key)


class ThreadStream:
    """Follows every run on one thread and yields the events its modes select."""

    def __init__(
        self,
        thread_id: str,
        *,
        user_id: str,
        stream_modes: list[str],
        list_runs: ThreadStreamRunLister,
        last_event_id: int | None = None,
        poll_interval_seconds: float = _POLL_INTERVAL_SECONDS,
    ) -> None:
        self._thread_id = thread_id
        self._channel_key = thread_broker_key(thread_id, user_id)
        self._modes = frozenset(stream_modes)
        self._follows_runs = bool(self._modes - {"state_update"})
        self._list_runs = list_runs
        self._cursor = last_event_id
        self._poll_interval = poll_interval_seconds
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._converter = EventConverter()
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._joined: list[_Tail] = []
        self._tail_deadlines: dict[str, asyncio.Timeout] = {}
        self._known_runs: set[str] = set()
        self._newest_created_at: datetime | None = None
        self._gap_sent = False
        self._read_to_its_end: ThreadStreamRun | None = None

    async def open(self) -> None:
        """Read the thread's runs and their stored events; call it before the response starts.

        Everything after this is new to the stream, so a run the client starts as
        soon as it has the response headers is sent from its first event.
        """
        if not self._follows_runs:
            return
        runs = await self._list_runs(None, ())
        self._read_to_its_end = self._run_read_to_its_end(runs)
        for run in runs:
            tail = await self._discover(run, initial=True)
            if tail is not None:
                self._joined.append(tail)

    def _run_read_to_its_end(self, runs: list[ThreadStreamRun]) -> ThreadStreamRun | None:
        """The run whose ``run_done`` is the cursor: once its events expire it must not look lost.

        Ids of overlapping runs can coincide, so this only holds back a gap, never events.
        """
        if self._cursor is None:
            return None
        for run in reversed(runs):
            base = _micros(run.created_at)
            if base is not None and base <= self._cursor:
                return run if (self._cursor - base) % _SEQ_SLOTS_PER_EVENT == _RUN_DONE_SLOT else None
        return None

    async def stream(self) -> AsyncGenerator[str, None]:
        """Yield SSE messages until the client disconnects; the stream never ends on its own."""
        try:
            if "state_update" in self._modes:
                self._start(self._channel_key, self._follow_thread_channel())
            for tail in self._joined:
                self._start(tail.run.run_id, self._follow_tail(tail))
            poller = asyncio.create_task(self._poll_new_runs())
            try:
                while True:
                    yield await self._queue.get()
            finally:
                poller.cancel()
                with anyio.CancelScope(shield=True), contextlib.suppress(asyncio.CancelledError):
                    await poller
        finally:
            for task in self._tasks.values():
                task.cancel()
            # A disconnect cancels through an anyio scope again and again; unshielded, it would
            # reach the followers through this await and cut off their unsubscribe.
            with anyio.CancelScope(shield=True):
                await asyncio.gather(*self._tasks.values(), return_exceptions=True)

    async def _discover(self, run: ThreadStreamRun, *, initial: bool) -> _Tail | None:
        """Send the stored events of a run seen for the first time; return its tail if it has one.

        Runs are read one after another, so a finished run's events go out before
        a later run's. Without ``Last-Event-ID``, runs in progress stream from now
        on as in langgraph-api: their history is in the thread state.
        """
        if run.run_id in self._known_runs:
            return None
        self._known_runs.add(run.run_id)
        if run.created_at is not None and (self._newest_created_at is None or run.created_at > self._newest_created_at):
            self._newest_created_at = run.created_at
        joined_live = initial and self._cursor is None
        if run.status in TERMINAL_RUN_STATUSES:
            if joined_live:
                return None  # finished before the client joined; the thread state has it
            if self._ended_before_cursor(run):
                return None  # its events are all older than the cursor
        try:
            return await self._send_history(run, initial=initial, joined_live=joined_live)
        except Exception:
            logger.exception("thread stream history failed", thread_id=self._thread_id, run_id=run.run_id)
            return None

    def _ended_before_cursor(self, run: ThreadStreamRun) -> bool:
        """Whether a finished run ended before the cursor, even if the ending instance's clock was behind."""
        if self._cursor is None or run.updated_at is None:
            return False
        ended = _micros(run.updated_at + _CLOCK_SKEW)
        return ended is not None and ended <= self._cursor

    def _read_before_cursor(self, run: ThreadStreamRun) -> bool:
        """Whether a finished run with no stored events was read before the cursor.

        Only a ``run_done`` cursor proves it: the cursor's own run, or a run that ended before
        that run was created. A run that overlapped it on an instance whose clock was behind
        by more than its length can still pass, and then its missed events go unreported.
        """
        read = self._read_to_its_end
        if read is None:
            return False
        if run.run_id == read.run_id:
            return True
        return run.updated_at is not None and read.created_at is not None and run.updated_at <= read.created_at

    def _start(self, key: str, follower: Awaitable[None]) -> None:
        task = asyncio.create_task(self._guard(key, follower))
        self._tasks[key] = task
        task.add_done_callback(lambda done: self._tasks.pop(key, None) if self._tasks.get(key) is done else None)

    async def _guard(self, key: str, follower: Awaitable[None]) -> None:
        """Run one follower; a failure ends that follower, never the connection."""
        try:
            await follower
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("thread stream follower failed", thread_id=self._thread_id, key=key)

    async def _poll_new_runs(self) -> None:
        if not self._follows_runs:
            return
        delay = self._poll_interval
        while True:
            await asyncio.sleep(delay)
            since = self._newest_created_at and self._newest_created_at - _CLOCK_SKEW
            followed = list(self._tail_deadlines)
            try:
                # On its own task: a disconnect must not cancel a query, which would drop its connection.
                listing = asyncio.ensure_future(self._list_runs(since, followed))
                _listings.add(listing)
                listing.add_done_callback(_finish_listing)
                runs = await asyncio.shield(listing)
            except (SQLAlchemyError, OSError):
                # A dropped database connection must not stop run discovery
                # while the response keeps the client connected.
                delay = min(delay * 2, _POLL_RETRY_MAX_SECONDS)
                logger.warning("thread stream poll failed", thread_id=self._thread_id, retry_in=delay, exc_info=True)
                continue
            delay = self._poll_interval
            # A run deleted before a worker took it is gone from the list and never publishes an end.
            active = {run.run_id for run in runs if run.status not in TERMINAL_RUN_STATUSES}
            for run_id in followed:
                deadline = None if run_id in active else self._tail_deadlines.pop(run_id, None)
                if deadline is not None:
                    deadline.reschedule(asyncio.get_running_loop().time() + _END_GRACE_SECONDS)
            for run in runs:
                tail = await self._discover(run, initial=False)
                if tail is not None:
                    self._start(run.run_id, self._follow_tail(tail))

    async def _send_history(self, run: ThreadStreamRun, *, initial: bool, joined_live: bool) -> _Tail | None:
        """Send a run's stored events, or only note them when joined live. Returns None after its end."""
        run_id = run.run_id
        terminal = run.status in TERMINAL_RUN_STATUSES
        # A finished run's broker made here only to read its replay buffer is
        # dropped afterwards, so following old runs doesn't pile up brokers.
        made_here = broker_manager.get_broker(run_id) is None
        broker = broker_manager.get_or_create_broker(run_id)
        try:
            stored = await broker.replay(None)
        finally:
            if terminal and made_here:
                broker_manager.remove_broker(run_id)
        if initial and terminal and not stored:
            # Discovery let it through, so it may have ended after the cursor.
            if not self._read_before_cursor(run):
                self._report_gap()
            return None

        # A run joined mid-way already sent its start event to whoever was watching then.
        tail = _Tail(run, set(), _RunState(_micros(run.created_at), started=joined_live and bool(stored)))
        if initial and stored and self._lost_before(stored[0][0], tail.state):
            self._report_gap()
        for event_id, raw in stored:
            if joined_live:
                if _unwrap(raw)[0] == "end":
                    break  # it ended while the client joined; the tail sends the end
                # Skipped history still counts, so an event gets the id a replay would give it.
                tail.state.seq_for(event_id)
            elif self._send(run_id, event_id, raw, tail.state):
                return None
            tail.sent.add(event_id)
        return tail

    async def _follow_tail(self, tail: _Tail) -> None:
        """Send a run's live events until its end, or until a finished run had time to publish one."""
        run, sent, state = tail
        run_id = run.run_id
        terminal = run.status in TERMINAL_RUN_STATUSES
        made_here = broker_manager.get_broker(run_id) is None
        broker = broker_manager.get_or_create_broker(run_id)
        try:
            async with asyncio.timeout(_END_GRACE_SECONDS if terminal else None) as deadline:
                if not terminal:
                    self._tail_deadlines[run_id] = deadline
                async for event_id, raw in broker.aiter():
                    # Redis can store an event without delivering it: published before the subscription,
                    # during a reconnect, or with a failed publish. Send those before the later event.
                    missed = _unwrap(raw)[0] == "end" or state.skips_to(event_id)
                    if missed and await self._send_missed(run_id, broker, sent, state):
                        return
                    if event_id in sent:
                        continue
                    sent.add(event_id)
                    if self._send(run_id, event_id, raw, state):
                        return
        except TimeoutError:
            logger.debug("thread stream run finished without an end event", run_id=run_id)
        finally:
            self._tail_deadlines.pop(run_id, None)
            if terminal and made_here:
                broker_manager.remove_broker(run_id)
        # Redis stops without yielding an end published before it subscribed; the buffer has it.
        if not await self._send_missed(run_id, broker, sent, state):
            self._send_run_done(run_id, state)

    async def _send_missed(self, run_id: str, broker: BaseRunBroker, sent: set[str], state: _RunState) -> bool:
        """Send the stored events the live tail did not deliver. Returns True at the run's end."""
        for event_id, raw in await broker.replay(None):
            if event_id in sent:
                continue
            sent.add(event_id)
            if self._send(run_id, event_id, raw, state):
                return True
        return False

    async def _follow_thread_channel(self) -> None:
        key = self._channel_key
        _thread_channel_followers[key] = _thread_channel_followers.get(key, 0) + 1
        try:
            broker = broker_manager.get_or_create_broker(key)
            async for _event_id, raw in broker.aiter():
                method, payload = _unwrap(raw)
                if method == "state_update":
                    self._put("state_update", payload, None)
        finally:
            remaining = _thread_channel_followers.pop(key) - 1
            if remaining:
                _thread_channel_followers[key] = remaining
            else:
                broker_manager.remove_broker(key)

    def _send(self, run_id: str, event_id: str, raw: Any, state: _RunState) -> bool:
        """Queue one broker event if the modes select it. Returns True at the run's end."""
        method, payload = _unwrap(raw)
        if method is None:
            return False
        if method == "metadata":
            state.started = True
        elif not state.started:
            # A v2 run stores no metadata event; announce it before its first event.
            state.started = True
            self._put("metadata", {"run_id": run_id, "attempt": 1}, state.base)
        seq = state.seq_for(event_id)
        if method == "end":
            self._put_run_done(run_id, seq)
            return True
        if _is_protocol_event(method, payload):
            # A v2 run's native protocol events belong to POST .../stream/events.
            return False
        self._put(method, payload, seq, raw=raw)
        return False

    def _send_run_done(self, run_id: str, state: _RunState) -> None:
        """End a run whose stored events stop before ``end``; its id follows the last event's."""
        self._put_run_done(run_id, state.seq_for(""))

    def _put_run_done(self, run_id: str, seq: int | None) -> None:
        self._put("metadata", {"status": "run_done", "run_id": run_id}, None if seq is None else seq + _RUN_DONE_SLOT)

    def _lost_before(self, first_event_id: str, state: _RunState) -> bool:
        """Whether Redis trimmed events past the cursor from the front of a long run's buffer."""
        ordinal = extract_event_sequence(first_event_id)
        if self._cursor is None or state.base is None or not _MAX_ORDINAL_STEP < ordinal < _FALLBACK_ORDINAL_FLOOR:
            return False
        return self._cursor < state.base + (ordinal - _MAX_ORDINAL_STEP) * _SEQ_SLOTS_PER_EVENT

    def _report_gap(self) -> None:
        """Events after the cursor are no longer stored: tell the client, once, to reload."""
        if not self._gap_sent:
            self._gap_sent = True
            self._queue.put_nowait(format_sse_message("gap", {"reason": "expired"}))

    def _put(self, event: str, data: Any, seq: int | None, *, raw: Any = None) -> None:
        """Queue one SSE message if the modes select it and it is past the cursor.

        A run event (``raw``) goes through the converter the run join stream
        uses, so both endpoints send it byte for byte the same.
        """
        if not _selected(event, data, self._modes):
            return
        if seq is not None and self._cursor is not None and seq <= self._cursor:
            return
        sse_id = None if seq is None else str(seq)
        message = self._converter.convert_raw_to_sse(sse_id or "", raw) if raw is not None else None
        self._queue.put_nowait(message or format_sse_message(event, data, sse_id))


class _RunState:
    """Maps a run's broker event ids to thread-ordered ids."""

    def __init__(self, base: int | None, *, started: bool) -> None:
        self.base = base
        self.started = started
        self._ordinal = 0

    def skips_to(self, event_id: str) -> bool:
        """Whether events may be missing between the last one seen and this one."""
        return extract_event_sequence(event_id) > self._ordinal + _MAX_ORDINAL_STEP

    def seq_for(self, event_id: str) -> int | None:
        ordinal = extract_event_sequence(event_id)
        if not 0 < ordinal < _FALLBACK_ORDINAL_FLOOR:
            ordinal = self._ordinal + 1
        self._ordinal = max(self._ordinal, ordinal)
        if self.base is None:
            return None
        return self.base + ordinal * _SEQ_SLOTS_PER_EVENT


class _Tail(NamedTuple):
    """A run whose end was not stored yet, and what was already sent of it."""

    run: ThreadStreamRun
    sent: set[str]
    state: _RunState


def _selected(event: str, data: Any, modes: frozenset[str]) -> bool:
    """Whether the stream modes select an event, as langgraph-api filters them."""
    if event == "gap":
        return True
    if "run_modes" in modes and event != "state_update":
        return True
    if "state_update" in modes and event == "state_update":
        return True
    if "lifecycle" in modes:
        if event == "interrupts":
            return True
        if event == "metadata" and isinstance(data, dict):
            return data.get("status") == "run_done" or ("run_id" in data and "attempt" in data)
    return False


def _micros(moment: datetime | None) -> int | None:
    """Microseconds since the epoch; a run's ``created_at`` in it is the base of its ids."""
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return (moment - _EPOCH) // timedelta(microseconds=1)


def _unwrap(raw: Any) -> tuple[str | None, Any]:
    if isinstance(raw, (tuple, list)) and len(raw) == 2 and isinstance(raw[0], str):
        return raw[0], raw[1]
    return None, None


def _is_protocol_event(method: str, payload: Any) -> bool:
    """A v2 run's stored event: the protocol envelope ``protocol.py`` builds around the method."""
    return (
        isinstance(payload, dict)
        and payload.get("type") == "event"
        and payload.get("method") == method
        and "seq" in payload
        and "params" in payload
    )
