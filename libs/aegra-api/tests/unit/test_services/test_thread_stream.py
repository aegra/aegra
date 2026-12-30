"""Tests for ThreadStream: the GET /threads/{thread_id}/stream event source."""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Collection, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import anyio
import pytest
from sqlalchemy.exc import OperationalError

from aegra_api.services import thread_stream as thread_stream_module
from aegra_api.services.broker import BrokerManager, RunBroker
from aegra_api.services.thread_stream import ThreadStream, ThreadStreamRun, publish_state_update

_THREAD = "thread-1"
_USER = "user-1"
_T0 = datetime(2026, 1, 1, tzinfo=UTC)
_BASE0 = int((_T0 - datetime(1970, 1, 1, tzinfo=UTC)) / timedelta(microseconds=1))


@pytest.fixture
def manager(monkeypatch: pytest.MonkeyPatch) -> Iterator[BrokerManager]:
    """Swap in a fresh in-memory broker manager for the stream under test."""
    mgr = BrokerManager()
    monkeypatch.setattr(thread_stream_module, "broker_manager", mgr)
    monkeypatch.setattr(thread_stream_module, "_END_GRACE_SECONDS", 0.2)
    yield mgr


class _Runs:
    """A mutable run list, so a test can add a run after the stream opened.

    Rows are ``(run_id, status, created_at)`` or with ``updated_at`` too;
    without it a run was last updated when it was created.
    """

    def __init__(self, *rows: tuple[Any, ...]) -> None:
        self.rows: list[tuple[Any, ...]] = list(rows)
        self.calls: list[datetime | None] = []

    async def __call__(self, created_after: datetime | None, run_ids: Collection[str]) -> list[ThreadStreamRun]:
        self.calls.append(created_after)
        runs = [ThreadStreamRun(*row) if len(row) == 4 else ThreadStreamRun(*row, row[2]) for row in self.rows]
        return [
            run
            for run in runs
            if created_after is None or (run.created_at and run.created_at >= created_after) or run.run_id in run_ids
        ]


async def _put(manager: BrokerManager, run_id: str, events: list[tuple[str, Any]], *, start: int = 1) -> None:
    broker = manager.get_or_create_broker(run_id)
    for offset, raw in enumerate(events):
        await broker.put(f"{run_id}_event_{start + offset}", raw)


def _parse(message: str) -> dict[str, Any]:
    frame: dict[str, Any] = {}
    for line in message.strip().splitlines():
        key, _, value = line.partition(": ")
        frame[key] = json.loads(value) if key == "data" else value
    return frame


class _Reader:
    """Reads a stream on a task, so waiting for a frame never cancels the stream itself."""

    def __init__(self, stream: ThreadStream) -> None:
        self._stream = stream
        self._generator: AsyncGenerator[str, None] = stream.stream()
        self._frames: asyncio.Queue[str] = asyncio.Queue()
        self._task = asyncio.create_task(self._read())

    async def _read(self) -> None:
        await self._stream.open()
        async for message in self._generator:
            self._frames.put_nowait(message)

    async def next(self, timeout: float = 2.0) -> dict[str, Any]:
        return _parse(await asyncio.wait_for(self._frames.get(), timeout))

    async def quiet(self, wait: float = 0.3) -> bool:
        """True if no frame arrives within ``wait`` seconds."""
        await asyncio.sleep(wait)
        return self._frames.empty()

    async def close(self) -> None:
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)
        await self._generator.aclose()


async def _take(stream: ThreadStream, count: int) -> list[dict[str, Any]]:
    """The first ``count`` frames, then close the stream."""
    reader = _Reader(stream)
    try:
        return [await reader.next() for _ in range(count)]
    finally:
        await reader.close()


def _stream(runs: _Runs, modes: list[str], *, cursor: int | None = None) -> ThreadStream:
    return ThreadStream(
        _THREAD,
        user_id=_USER,
        stream_modes=modes,
        list_runs=runs,
        last_event_id=cursor,
        poll_interval_seconds=0.01,
    )


def _legacy_run(run_id: str) -> list[tuple[str, Any]]:
    return [
        ("metadata", {"run_id": run_id, "attempt": 1}),
        ("values", {"messages": ["hi"]}),
        ("end", {"status": "success"}),
    ]


class TestLifecycle:
    async def test_a_run_started_after_joining_sends_start_and_run_done(self, manager: BrokerManager) -> None:
        runs = _Runs()
        reader = _Reader(_stream(runs, ["lifecycle"]))
        try:
            assert await reader.quiet(0.05)
            runs.rows.append(("run-1", "running", _T0))
            await _put(manager, "run-1", _legacy_run("run-1"))
            first = await reader.next()
            second = await reader.next()
        finally:
            await reader.close()

        assert first == {"event": "metadata", "data": {"run_id": "run-1", "attempt": 1}, "id": str(_BASE0 + 16)}
        assert second == {
            "event": "metadata",
            "data": {"status": "run_done", "run_id": "run-1"},
            "id": str(_BASE0 + 3 * 16 + 1),
        }

    async def test_interrupts_answered_is_a_lifecycle_event(self, manager: BrokerManager) -> None:
        answered = {"run_id": "run-1", "answered": ["a" * 32]}
        await _put(
            manager,
            "run-1",
            [("metadata", {"run_id": "run-1", "attempt": 1}), ("interrupts", answered), ("end", {"status": "success"})],
        )
        frames = await _take(_stream(_Runs(("run-1", "running", _T0)), ["lifecycle"], cursor=0), 3)

        assert [frame["event"] for frame in frames] == ["metadata", "interrupts", "metadata"]
        assert frames[1]["data"] == answered

    async def test_run_events_are_not_lifecycle_events(self, manager: BrokerManager) -> None:
        await _put(manager, "run-1", _legacy_run("run-1"))
        frames = await _take(_stream(_Runs(("run-1", "running", _T0)), ["lifecycle"], cursor=0), 2)

        assert [frame["data"].get("status") for frame in frames] == [None, "run_done"]


class TestRunModes:
    async def test_every_run_event_is_sent_and_end_becomes_run_done(self, manager: BrokerManager) -> None:
        await _put(manager, "run-1", _legacy_run("run-1"))
        frames = await _take(_stream(_Runs(("run-1", "running", _T0)), ["run_modes"], cursor=0), 3)

        assert [frame["event"] for frame in frames] == ["metadata", "values", "metadata"]
        assert frames[1]["data"] == {"messages": ["hi"]}
        assert frames[2]["data"] == {"status": "run_done", "run_id": "run-1"}

    async def test_v2_run_gets_a_start_event_and_its_protocol_events_stay_on_v2(self, manager: BrokerManager) -> None:
        protocol_event = {"type": "event", "seq": 1, "method": "values", "params": {"namespace": [], "data": {"x": 1}}}
        await _put(manager, "run-1", [("values", protocol_event), ("end", {"status": "success"})])
        frames = await _take(_stream(_Runs(("run-1", "running", _T0)), ["run_modes"], cursor=0), 2)

        assert frames[0] == {"event": "metadata", "data": {"run_id": "run-1", "attempt": 1}, "id": str(_BASE0)}
        assert frames[1]["data"] == {"status": "run_done", "run_id": "run-1"}

    async def test_a_custom_payload_shaped_like_a_protocol_event_is_still_sent(self, manager: BrokerManager) -> None:
        custom = {"type": "event", "params": {"note": "user data"}}
        await _put(manager, "run-1", [("metadata", {"run_id": "run-1", "attempt": 1}), ("custom", custom)])
        frames = await _take(_stream(_Runs(("run-1", "running", _T0)), ["run_modes"], cursor=0), 2)

        assert frames[1] == {"event": "custom", "data": custom, "id": str(_BASE0 + 2 * 16)}


class TestJoining:
    async def test_without_cursor_a_running_run_streams_from_now_on(self, manager: BrokerManager) -> None:
        await _put(manager, "run-1", _legacy_run("run-1")[:2])
        reader = _Reader(_stream(_Runs(("run-1", "running", _T0)), ["run_modes"]))
        try:
            assert await reader.quiet()
            await _put(manager, "run-1", [("values", {"messages": ["later"]})], start=3)
            frame = await reader.next()
        finally:
            await reader.close()

        assert frame["data"] == {"messages": ["later"]}
        assert frame["id"] == str(_BASE0 + 3 * 16)

    async def test_a_fallback_id_is_the_same_live_and_replayed(self, manager: BrokerManager) -> None:
        await _put(manager, "run-1", _legacy_run("run-1")[:2])
        runs = _Runs(("run-1", "running", _T0))
        live = _Reader(_stream(runs, ["run_modes"]))
        try:
            assert await live.quiet(0.05)
            # allocate_event_id numbers by epoch ms when Redis INCR fails.
            await _put(manager, "run-1", [("values", {"messages": ["later"]})], start=1_767_225_600_000)
            live_frame = await live.next()
        finally:
            await live.close()
        replayed = await _take(_stream(runs, ["run_modes"], cursor=0), 3)

        assert live_frame == replayed[2]

    async def test_without_cursor_finished_runs_send_nothing(self, manager: BrokerManager) -> None:
        await _put(manager, "run-1", _legacy_run("run-1"))
        reader = _Reader(_stream(_Runs(("run-1", "success", _T0)), ["run_modes"]))
        try:
            assert await reader.quiet()
        finally:
            await reader.close()

    async def test_cursor_resumes_across_runs(self, manager: BrokerManager) -> None:
        later = _T0 + timedelta(seconds=1)
        await _put(manager, "run-1", _legacy_run("run-1"))
        await _put(manager, "run-2", _legacy_run("run-2"))
        runs = _Runs(("run-1", "success", _T0, later), ("run-2", "running", later))
        cursor = _BASE0 + 2 * 16  # run-1's values event
        frames = await _take(_stream(runs, ["lifecycle"], cursor=cursor), 3)

        assert [(frame["data"]["run_id"], frame["data"].get("status")) for frame in frames] == [
            ("run-1", "run_done"),
            ("run-2", None),
            ("run-2", "run_done"),
        ]

    async def test_same_event_has_the_same_id_on_every_connection(self, manager: BrokerManager) -> None:
        await _put(manager, "run-1", _legacy_run("run-1"))
        runs = _Runs(("run-1", "success", _T0))
        first = await _take(_stream(runs, ["run_modes"], cursor=0), 3)
        second = await _take(_stream(runs, ["run_modes"], cursor=0), 3)

        assert [frame["id"] for frame in first] == [frame["id"] for frame in second]

    async def test_expired_run_after_cursor_sends_one_gap(self, manager: BrokerManager) -> None:
        runs = _Runs(("run-1", "success", _T0), ("run-2", "error", _T0 + timedelta(seconds=1)))
        frames = await _take(_stream(runs, ["lifecycle"], cursor=_BASE0 - 1), 1)

        assert frames == [{"event": "gap", "data": {"reason": "expired"}}]

    async def test_resuming_from_run_done_after_expiry_is_not_a_gap(self, manager: BrokerManager) -> None:
        await _put(manager, "run-1", _legacy_run("run-1"))
        runs = _Runs(("run-1", "success", _T0, _T0 + timedelta(seconds=1)))
        values, done = (await _take(_stream(runs, ["run_modes"], cursor=0), 3))[1:]
        manager.remove_broker("run-1")

        reader = _Reader(_stream(runs, ["run_modes"], cursor=int(done["id"])))
        try:
            assert await reader.quiet(0.1)
        finally:
            await reader.close()
        missed_the_end = await _take(_stream(runs, ["run_modes"], cursor=int(values["id"])), 1)
        assert missed_the_end[0]["event"] == "gap"

    async def test_run_done_cursor_does_not_skip_an_overlapping_run(self, manager: BrokerManager) -> None:
        # run-2 starts 16 us after run-1, so run-1's run_done id could be one of its own.
        overlap = _T0 + timedelta(microseconds=16)
        await _put(manager, "run-1", _legacy_run("run-1"))
        await _put(manager, "run-2", _legacy_run("run-2"))
        runs = _Runs(("run-1", "success", _T0, _T0 + timedelta(seconds=1)), ("run-2", "running", overlap))
        run_done = _BASE0 + 3 * 16 + 1
        frames = await _take(_stream(runs, ["run_modes"], cursor=run_done), 1)

        assert frames[0]["data"] == {"status": "run_done", "run_id": "run-2"}

    async def test_run_finished_by_an_instance_with_a_slower_clock_is_resumed(self, manager: BrokerManager) -> None:
        await _put(manager, "run-1", _legacy_run("run-1"))
        runs = _Runs(("run-1", "success", _T0, _T0 - timedelta(seconds=2)))
        frames = await _take(_stream(runs, ["run_modes"], cursor=_BASE0 + 16), 2)

        assert frames[0]["data"] == {"messages": ["hi"]}
        assert frames[1]["data"] == {"status": "run_done", "run_id": "run-1"}

    async def test_expired_run_finished_by_an_instance_with_a_slower_clock_is_a_gap(
        self, manager: BrokerManager
    ) -> None:
        runs = _Runs(("run-1", "success", _T0, _T0 - timedelta(seconds=2)))
        frames = await _take(_stream(runs, ["run_modes"], cursor=_BASE0 + 16), 1)

        assert frames == [{"event": "gap", "data": {"reason": "expired"}}]

    @pytest.mark.parametrize("status", ["running", "success"])
    @pytest.mark.parametrize(
        ("read_to", "events"),
        [
            (3, ["gap", "values", "values", "metadata"]),
            (99, ["values", "values", "metadata"]),
            (101, ["values", "metadata"]),
        ],
    )
    async def test_trimmed_buffer_is_a_gap_only_when_the_cursor_is_before_it(
        self, manager: BrokerManager, status: str, read_to: int, events: list[str]
    ) -> None:
        """Redis keeps a run's latest events and numbers them in steps of two: here 101 and later are left."""
        broker = manager.get_or_create_broker("run-1")
        for ordinal, raw in ((101, ("values", {"n": 1})), (103, ("values", {"n": 2})), (105, ("end", {}))):
            await broker.put(f"run-1_event_{ordinal}", raw)
        runs = _Runs(("run-1", status, _T0, _T0 + timedelta(minutes=1)))
        frames = await _take(_stream(runs, ["run_modes"], cursor=_BASE0 + read_to * 16), len(events))

        assert [frame["event"] for frame in frames] == events
        assert frames[-1]["data"] == {"status": "run_done", "run_id": "run-1"}

    async def test_expired_run_before_cursor_is_not_a_gap(self, manager: BrokerManager) -> None:
        reader = _Reader(_stream(_Runs(("run-1", "success", _T0)), ["lifecycle"], cursor=_BASE0 + 1))
        try:
            assert await reader.quiet()
        finally:
            await reader.close()

    async def test_expired_run_that_ended_before_the_cursor_run_started_is_not_a_gap(
        self, manager: BrokerManager
    ) -> None:
        later = _T0 + timedelta(seconds=3)
        runs = _Runs(
            ("run-1", "success", _T0, _T0 + timedelta(seconds=1)),
            ("run-2", "success", later, later + timedelta(seconds=1)),
        )
        cursor = _BASE0 + 3_000_000 + 16 + 1  # run-2's run_done
        reader = _Reader(_stream(runs, ["run_modes"], cursor=cursor))
        try:
            assert await reader.quiet()
        finally:
            await reader.close()

    async def test_expired_run_that_ended_after_the_cursor_run_started_is_a_gap(self, manager: BrokerManager) -> None:
        later = _T0 + timedelta(seconds=3)
        runs = _Runs(
            ("run-1", "success", _T0, _T0 + timedelta(seconds=5)),
            ("run-2", "success", later, later + timedelta(seconds=1)),
        )
        cursor = _BASE0 + 3_000_000 + 16 + 1  # run-2's run_done
        frames = await _take(_stream(runs, ["run_modes"], cursor=cursor), 1)

        assert frames == [{"event": "gap", "data": {"reason": "expired"}}]

    async def test_finished_runs_read_from_history_leave_no_broker(self, manager: BrokerManager) -> None:
        reader = _Reader(_stream(_Runs(("run-1", "success", _T0)), ["lifecycle"], cursor=0))
        try:
            assert await reader.next() == {"event": "gap", "data": {"reason": "expired"}}
        finally:
            await reader.close()

        assert manager.get_broker("run-1") is None


class _SubscribesTooLate(RunBroker):
    """A broker whose live tail opens after the run ended, as Redis pub/sub can."""

    async def aiter(self) -> AsyncIterator[tuple[str, Any]]:
        return
        yield


class _MissesEventsBeforeSubscribing(RunBroker):
    """A broker whose live tail delivers only the end, as Redis does after a late subscribe."""

    async def aiter(self) -> AsyncIterator[tuple[str, Any]]:
        while not any(payload[0] == "end" for _, payload in self._replay_buffer):
            await asyncio.sleep(0.005)
        yield self._replay_buffer[-1]


class _StoresWithoutPublishing(RunBroker):
    """A broker that stores every event but can skip the live delivery, as a failed Redis publish does."""

    async def put(self, event_id: str, payload: Any, *, resumable: bool = True, live: bool = True) -> None:
        self._replay_buffer.append((event_id, payload))
        if live:
            for queue in self._subscribers:
                queue.put_nowait((event_id, payload))


class TestRunEnd:
    async def test_an_event_stored_but_not_published_is_sent_before_the_end(self, manager: BrokerManager) -> None:
        broker = _StoresWithoutPublishing("run-1")
        manager._brokers["run-1"] = broker
        await broker.put("run-1_event_1", ("metadata", {"run_id": "run-1", "attempt": 1}))
        reader = _Reader(_stream(_Runs(("run-1", "running", _T0)), ["run_modes"], cursor=0))
        try:
            await reader.next()
            await broker.put("run-1_event_2", ("values", {"step": 1}))
            assert (await reader.next())["data"] == {"step": 1}
            await broker.put("run-1_event_3", ("values", {"step": 2}), live=False)
            await broker.put("run-1_event_4", ("end", {"status": "success"}))
            missed = await reader.next()
            done = await reader.next()
        finally:
            await reader.close()

        assert (missed["data"], missed["id"]) == ({"step": 2}, str(_BASE0 + 3 * 16))
        assert done["data"] == {"status": "run_done", "run_id": "run-1"}

    async def test_events_published_before_subscribing_are_sent_before_the_end(self, manager: BrokerManager) -> None:
        broker = _MissesEventsBeforeSubscribing("run-1")
        manager._brokers["run-1"] = broker
        await broker.put("run-1_event_1", ("metadata", {"run_id": "run-1", "attempt": 1}))
        runs = _Runs(("run-1", "running", _T0))
        reader = _Reader(_stream(runs, ["run_modes"], cursor=0))
        try:
            start = await reader.next()
            await broker.put("run-1_event_2", ("values", {"step": 1}))
            await broker.put("run-1_event_3", ("end", {"status": "success"}))
            values = await reader.next()
            done = await reader.next()
        finally:
            await reader.close()

        assert start["event"] == "metadata"
        assert (values["event"], values["id"]) == ("values", str(_BASE0 + 2 * 16))
        assert done["data"] == {"status": "run_done", "run_id": "run-1"}

    async def test_end_published_between_replay_and_subscribe_is_still_sent(self, manager: BrokerManager) -> None:
        broker = _SubscribesTooLate("run-1")
        manager._brokers["run-1"] = broker
        runs = _Runs()
        reader = _Reader(_stream(runs, ["lifecycle"]))
        try:
            assert await reader.quiet(0.05)
            await broker.put("run-1_event_1", ("metadata", {"run_id": "run-1", "attempt": 1}))
            runs.rows.append(("run-1", "running", _T0))
            start = await reader.next()
            await broker.put("run-1_event_2", ("end", {"status": "success"}))
            done = await reader.next()
        finally:
            await reader.close()

        assert start["data"] == {"run_id": "run-1", "attempt": 1}
        assert done == {
            "event": "metadata",
            "data": {"status": "run_done", "run_id": "run-1"},
            "id": str(_BASE0 + 2 * 16 + 1),
        }

    async def test_finished_run_whose_end_is_not_stored_yet_still_ends(self, manager: BrokerManager) -> None:
        # The executor saves the final status before it publishes ``end``.
        await _put(manager, "run-1", _legacy_run("run-1")[:2])
        runs = _Runs()
        reader = _Reader(_stream(runs, ["lifecycle"]))
        try:
            assert await reader.quiet(0.05)
            runs.rows.append(("run-1", "success", _T0))
            frames = [await reader.next(), await reader.next()]
        finally:
            await reader.close()

        assert frames[1] == {
            "event": "metadata",
            "data": {"status": "run_done", "run_id": "run-1"},
            "id": str(_BASE0 + 3 * 16 + 1),
        }

    async def test_a_missed_event_is_sent_before_the_next_one_with_its_own_id(self, manager: BrokerManager) -> None:
        # Redis numbers a run's events 1, 3, 5: it counts the id allocation and the buffer write.
        broker = _StoresWithoutPublishing("run-1")
        manager._brokers["run-1"] = broker
        await broker.put("run-1_event_1", ("metadata", {"run_id": "run-1", "attempt": 1}))
        reader = _Reader(_stream(_Runs(("run-1", "running", _T0)), ["run_modes"], cursor=0))
        try:
            await reader.next()
            await broker.put("run-1_event_3", ("values", {"step": 1}), live=False)
            await broker.put("run-1_event_5", ("values", {"step": 2}))
            frames = [await reader.next(), await reader.next()]
            assert await reader.quiet(0.05)
        finally:
            await reader.close()

        assert [(frame["data"]["step"], frame["id"]) for frame in frames] == [
            (1, str(_BASE0 + 3 * 16)),
            (2, str(_BASE0 + 5 * 16)),
        ]

    async def test_a_followed_run_failed_without_an_end_event_still_ends(self, manager: BrokerManager) -> None:
        # The lease reaper fails a run whose worker is gone without publishing anything.
        await _put(manager, "run-1", _legacy_run("run-1")[:2])
        runs = _Runs(("run-1", "running", _T0), ("run-2", "success", _T0 + timedelta(seconds=1)))
        reader = _Reader(_stream(runs, ["lifecycle"]))
        try:
            assert await reader.quiet(0.05)
            runs.rows[0] = ("run-1", "error", _T0)
            frame = await reader.next()
        finally:
            await reader.close()

        assert frame["data"] == {"status": "run_done", "run_id": "run-1"}

    async def test_an_error_published_after_the_final_status_is_sent(self, manager: BrokerManager) -> None:
        # The executor saves the final status before it publishes ``error`` and ``end``.
        await _put(manager, "run-1", _legacy_run("run-1")[:1])
        runs = _Runs()
        reader = _Reader(_stream(runs, ["run_modes"]))
        try:
            assert await reader.quiet(0.05)
            runs.rows.append(("run-1", "error", _T0))
            await reader.next()
            await _put(manager, "run-1", [("error", {"error": "ValueError"}), ("end", {"status": "error"})], start=2)
            frames = [await reader.next(), await reader.next()]
        finally:
            await reader.close()

        assert [frame["event"] for frame in frames] == ["error", "metadata"]
        assert frames[1]["data"]["status"] == "run_done"


class _SlowReplay(RunBroker):
    async def replay(self, last_event_id: str | None) -> list[tuple[str, Any]]:
        await asyncio.sleep(0.1)
        return await super().replay(last_event_id)


class TestOpen:
    async def test_finished_runs_replay_in_order_whatever_redis_answers_first(self, manager: BrokerManager) -> None:
        manager._brokers["run-1"] = _SlowReplay("run-1")
        await _put(manager, "run-1", _legacy_run("run-1"))
        await _put(manager, "run-2", _legacy_run("run-2"))
        runs = _Runs(("run-1", "success", _T0), ("run-2", "success", _T0 + timedelta(seconds=1)))
        frames = await _take(_stream(runs, ["run_modes"], cursor=0), 6)

        ids = [int(frame["id"]) for frame in frames]
        assert ids == sorted(ids)

    async def test_a_run_started_once_the_stream_is_open_is_sent_from_its_start(self, manager: BrokerManager) -> None:
        runs = _Runs()
        stream = _stream(runs, ["lifecycle"])
        await stream.open()
        # The response headers are out, but nothing has read the body yet.
        await _put(manager, "run-1", _legacy_run("run-1"))
        runs.rows.append(("run-1", "success", _T0))
        generator = stream.stream()
        try:
            frames = [_parse(await asyncio.wait_for(anext(generator), 2)) for _ in range(2)]
        finally:
            await generator.aclose()

        assert [frame["data"].get("status") for frame in frames] == [None, "run_done"]

    async def test_a_run_that_ends_while_the_client_joins_still_reports_its_end(self, manager: BrokerManager) -> None:
        await _put(manager, "run-1", _legacy_run("run-1"))
        frames = await _take(_stream(_Runs(("run-1", "running", _T0)), ["lifecycle"]), 1)

        assert frames[0]["data"] == {"status": "run_done", "run_id": "run-1"}


class _SlowToUnsubscribe(RunBroker):
    unsubscribed = False

    async def aiter(self) -> AsyncIterator[tuple[str, Any]]:
        try:
            async for event in super().aiter():
                yield event
        finally:
            await asyncio.sleep(0.05)
            self.unsubscribed = True


class TestDisconnect:
    """sse-starlette cancels the response through an anyio scope, which keeps cancelling whatever is awaited."""

    async def _disconnect(self, stream: ThreadStream, when: asyncio.Event) -> None:
        async def respond() -> None:
            async for _ in stream.stream():
                pass

        await stream.open()
        async with anyio.create_task_group() as group:
            group.start_soon(respond)
            await asyncio.wait_for(when.wait(), 2)
            group.cancel_scope.cancel()

    async def test_a_poll_in_progress_finishes_its_query(self, manager: BrokerManager) -> None:
        polling, finished = asyncio.Event(), asyncio.Event()

        async def list_runs(created_after: datetime | None, run_ids: Collection[str]) -> list[ThreadStreamRun]:
            if opened:
                polling.set()
                await asyncio.sleep(0.05)
                finished.set()
            opened.append(True)
            return []

        opened: list[bool] = []
        stream = ThreadStream(
            _THREAD, user_id=_USER, stream_modes=["lifecycle"], list_runs=list_runs, poll_interval_seconds=0.01
        )
        await self._disconnect(stream, polling)

        await asyncio.wait_for(finished.wait(), 2)

    async def test_run_subscriptions_are_closed(self, manager: BrokerManager) -> None:
        broker = _SlowToUnsubscribe("run-1")
        manager._brokers["run-1"] = broker
        following = asyncio.Event()
        stream = _stream(_Runs(("run-1", "running", _T0)), ["lifecycle"])
        asyncio.get_running_loop().call_later(0.05, following.set)
        await self._disconnect(stream, following)

        assert broker.unsubscribed


class TestPolling:
    async def test_a_failed_poll_is_retried(self, manager: BrokerManager) -> None:
        runs = _Runs()
        failures = [OperationalError("SELECT", {}, Exception("connection reset"))]

        async def flaky(created_after: datetime | None, run_ids: Collection[str]) -> list[ThreadStreamRun]:
            if failures and runs.calls:
                runs.calls.append(created_after)
                raise failures.pop()
            return await runs(created_after, run_ids)

        stream = ThreadStream(
            _THREAD, user_id=_USER, stream_modes=["lifecycle"], list_runs=flaky, poll_interval_seconds=0.01
        )
        reader = _Reader(stream)
        try:
            assert await reader.quiet(0.05)
            assert not failures
            runs.rows.append(("run-1", "running", _T0))
            await _put(manager, "run-1", _legacy_run("run-1"))
            frame = await reader.next()
        finally:
            await reader.close()

        assert frame["data"] == {"run_id": "run-1", "attempt": 1}

    async def test_polls_ask_only_for_runs_from_the_newest_one_seen(self, manager: BrokerManager) -> None:
        later = _T0 + timedelta(seconds=1)
        runs = _Runs(("run-1", "success", _T0), ("run-2", "success", later))
        reader = _Reader(_stream(runs, ["lifecycle"]))
        try:
            assert await reader.quiet(0.05)
        finally:
            await reader.close()

        assert runs.calls[0] is None
        assert set(runs.calls[1:]) == {later - thread_stream_module._CLOCK_SKEW}

    async def test_a_run_stamped_by_a_slower_clock_is_still_found(self, manager: BrokerManager) -> None:
        runs = _Runs(("run-1", "success", _T0))
        reader = _Reader(_stream(runs, ["lifecycle"]))
        try:
            assert await reader.quiet(0.05)
            await _put(manager, "run-2", _legacy_run("run-2"))
            runs.rows.append(("run-2", "running", _T0 - timedelta(seconds=2)))
            frame = await reader.next()
        finally:
            await reader.close()

        assert frame["data"] == {"run_id": "run-2", "attempt": 1}

    async def test_a_followed_run_that_is_deleted_ends(self, manager: BrokerManager) -> None:
        runs = _Runs(("run-1", "pending", _T0))
        reader = _Reader(_stream(runs, ["lifecycle"]))
        try:
            assert await reader.quiet(0.05)
            runs.rows.clear()
            frame = await reader.next()
        finally:
            await reader.close()

        assert frame["data"] == {"status": "run_done", "run_id": "run-1"}


class TestStateUpdate:
    async def test_state_update_reaches_state_update_streams_only(self, manager: BrokerManager) -> None:
        watching = _Reader(_stream(_Runs(), ["state_update"]))
        lifecycle = _Reader(_stream(_Runs(), ["lifecycle"]))
        try:
            assert await watching.quiet(0.05)
            await publish_state_update(_THREAD, {"values": {"x": 1}}, user_id=_USER)
            frame = await watching.next()
            assert await lifecycle.quiet()
        finally:
            await watching.close()
            await lifecycle.close()

        assert frame["event"] == "state_update"
        assert frame["data"] == {"state": {"values": {"x": 1}}, "thread_id": _THREAD}
        # Live only and without an id, so it can't move a client's cursor past
        # run events still to come.
        assert "id" not in frame

    async def test_thread_channel_broker_goes_with_its_last_stream(self, manager: BrokerManager) -> None:
        key = thread_stream_module.thread_broker_key(_THREAD, _USER)
        first = _Reader(_stream(_Runs(), ["state_update"]))
        second = _Reader(_stream(_Runs(), ["state_update"]))
        await asyncio.sleep(0.05)
        await first.close()
        await publish_state_update(_THREAD, {"values": {"x": 2}}, user_id=_USER)
        frame = await second.next()
        await second.close()

        assert frame["data"]["state"] == {"values": {"x": 2}}
        assert manager.get_broker(key) is None

    async def test_publishing_with_nobody_following_leaves_no_broker(self, manager: BrokerManager) -> None:
        await publish_state_update(_THREAD, {"values": {"x": 1}}, user_id=_USER)

        assert manager.get_broker(thread_stream_module.thread_broker_key(_THREAD, _USER)) is None

    async def test_another_owner_of_a_reused_thread_id_is_not_followed(self, manager: BrokerManager) -> None:
        reader = _Reader(_stream(_Runs(), ["state_update"]))
        try:
            assert await reader.quiet(0.05)
            await publish_state_update(_THREAD, {"values": {"secret": 1}}, user_id="user-2")
            assert await reader.quiet()
        finally:
            await reader.close()

    def test_channel_keys_of_different_owners_never_collide(self) -> None:
        key = thread_stream_module.thread_broker_key

        assert key("b:c", "a") != key("c", "a:b")

    async def test_state_update_alone_never_lists_runs(self, manager: BrokerManager) -> None:
        runs = _Runs(("run-1", "success", _T0))
        reader = _Reader(_stream(runs, ["state_update"], cursor=0))
        try:
            assert await reader.quiet(0.1)
        finally:
            await reader.close()

        assert runs.calls == []

    async def test_run_modes_does_not_include_state_update(self, manager: BrokerManager) -> None:
        reader = _Reader(_stream(_Runs(), ["run_modes"]))
        try:
            assert await reader.quiet(0.05)
            await publish_state_update(_THREAD, {"values": {}}, user_id=_USER)
            assert await reader.quiet()
        finally:
            await reader.close()


class TestSelection:
    @pytest.mark.parametrize(
        ("event", "data", "modes", "selected"),
        [
            ("values", {}, {"run_modes"}, True),
            ("state_update", {}, {"run_modes"}, False),
            ("state_update", {}, {"state_update"}, True),
            ("values", {}, {"lifecycle"}, False),
            ("interrupts", {"run_id": "r", "answered": []}, {"lifecycle"}, True),
            ("metadata", {"run_id": "r", "attempt": 1}, {"lifecycle"}, True),
            ("metadata", {"status": "run_done", "run_id": "r"}, {"lifecycle"}, True),
            ("metadata", {"run_id": "r"}, {"lifecycle"}, False),
            ("gap", {"reason": "expired"}, {"lifecycle"}, True),
        ],
    )
    def test_matches_langgraph_api_filter(self, event: str, data: Any, modes: set[str], selected: bool) -> None:
        assert thread_stream_module._selected(event, data, frozenset(modes)) is selected
