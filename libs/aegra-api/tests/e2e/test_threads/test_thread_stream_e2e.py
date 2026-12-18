"""E2E: GET /threads/{thread_id}/stream follows runs another client starts."""

import asyncio
from typing import Any

import pytest
from langgraph_sdk.errors import NotFoundError

from tests.e2e._utils import await_terminal_run, elog, get_e2e_client

GRAPH = "stress_test"
QUICK_RUN = {"messages": [{"role": "user", "content": '{"delay": 0.2, "steps": 1}'}]}


async def _collect(stream: Any, out: list[Any], stop: asyncio.Event) -> None:
    # The SDK's join_stream is a coroutine that returns the async iterator.
    async for part in await stream:
        out.append(part)
        if stop.is_set():
            return


async def _wait_for(parts: list[Any], check: Any, timeout: float = 20.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not any(check(part) for part in parts):
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(f"event not received within {timeout}s; got {[p.event for p in parts]}")
        await asyncio.sleep(0.1)


def _is_start(run_id: str) -> Any:
    return lambda p: p.event == "metadata" and p.data.get("run_id") == run_id and "attempt" in p.data


def _is_done(run_id: str) -> Any:
    return lambda p: p.event == "metadata" and p.data == {"status": "run_done", "run_id": run_id}


async def _watch(thread_id: str, parts: list[Any], **kwargs: Any) -> asyncio.Task[None]:
    watcher = get_e2e_client()
    task = asyncio.create_task(_collect(watcher.threads.join_stream(thread_id, **kwargs), parts, asyncio.Event()))
    await asyncio.sleep(0.5)  # let the connection open before the run starts
    return task


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_lifecycle_reports_a_run_started_by_another_client() -> None:
    client = get_e2e_client()
    thread = await client.threads.create()
    thread_id = thread["thread_id"]
    parts: list[Any] = []
    task = await _watch(thread_id, parts, stream_mode="lifecycle")
    try:
        run = await client.runs.create(thread_id, GRAPH, input=QUICK_RUN)
        await _wait_for(parts, _is_start(run["run_id"]))
        await _wait_for(parts, _is_done(run["run_id"]))
        elog("thread stream lifecycle", [(p.event, p.data) for p in parts])
        assert {p.event for p in parts} == {"metadata"}
    finally:
        task.cancel()


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_run_modes_carries_the_run_output() -> None:
    client = get_e2e_client()
    thread_id = (await client.threads.create())["thread_id"]
    parts: list[Any] = []
    task = await _watch(thread_id, parts)
    try:
        run = await client.runs.create(thread_id, GRAPH, input=QUICK_RUN)
        await _wait_for(parts, _is_done(run["run_id"]))
        assert any(p.event == "values" for p in parts)
    finally:
        task.cancel()


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_state_update_reports_an_edit_from_another_client() -> None:
    client = get_e2e_client()
    thread_id = (await client.threads.create())["thread_id"]
    run = await client.runs.create(thread_id, GRAPH, input=QUICK_RUN)
    await await_terminal_run(client, thread_id, run["run_id"])
    parts: list[Any] = []
    task = await _watch(thread_id, parts, stream_mode="state_update")
    try:
        await client.threads.update_state(thread_id, {"step_count": 42})
        await _wait_for(parts, lambda p: p.event == "state_update")
        update = next(p for p in parts if p.event == "state_update")
        assert update.data["thread_id"] == thread_id
        assert update.data["state"]["values"]["step_count"] == 42
    finally:
        task.cancel()


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_last_event_id_resumes_after_the_cursor() -> None:
    client = get_e2e_client()
    thread_id = (await client.threads.create())["thread_id"]
    run = await client.runs.create(thread_id, GRAPH, input=QUICK_RUN)
    await await_terminal_run(client, thread_id, run["run_id"])

    replayed: list[Any] = []
    task = await _watch(thread_id, replayed, stream_mode="lifecycle", last_event_id="-")
    try:
        await _wait_for(replayed, _is_done(run["run_id"]))
    finally:
        task.cancel()
    start = next(p for p in replayed if _is_start(run["run_id"])(p))
    assert start.id is not None

    resumed: list[Any] = []
    task = await _watch(thread_id, resumed, stream_mode="lifecycle", last_event_id=start.id)
    try:
        await _wait_for(resumed, _is_done(run["run_id"]))
        assert not any(_is_start(run["run_id"])(p) for p in resumed)
    finally:
        task.cancel()


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_unknown_thread_is_not_found() -> None:
    client = get_e2e_client()
    with pytest.raises(NotFoundError):
        async for _ in await client.threads.join_stream("00000000-0000-4000-8000-000000000000"):
            break
