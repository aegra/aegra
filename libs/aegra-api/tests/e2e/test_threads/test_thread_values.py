"""E2E: thread responses carry the latest checkpoint's values and task-keyed interrupts (#648)."""

import json
from typing import Any
from uuid import uuid4

import httpx
import pytest

from aegra_api.settings import settings
from tests.e2e._utils import await_terminal_run, elog, get_e2e_client


def _stress_input(**config: Any) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": json.dumps({"steps": 1, "delay": 0, **config})}]}


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_async_subagent_check_reads_the_result_from_thread_values() -> None:
    """deepagents' check_async_task polls the run, then reads the answer from threads.get()."""
    client = get_e2e_client()
    thread = await client.threads.create()
    assert thread["values"] is None
    assert thread["interrupts"] == {}

    run = await client.runs.create(thread["thread_id"], "stress_test", input=_stress_input())
    finished = await await_terminal_run(client, thread["thread_id"], run["run_id"])
    assert finished["status"] == "success"

    fetched = await client.threads.get(thread["thread_id"])
    elog("threads.get after run", fetched)
    state = await client.threads.get_state(thread["thread_id"])
    assert fetched["values"] == state["values"]
    assert json.loads(fetched["values"]["messages"][-1]["content"])["status"] == "completed"
    assert fetched["interrupts"] == {}


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_search_and_update_return_values_but_the_unpaginated_list_does_not() -> None:
    client = get_e2e_client()
    label = str(uuid4())
    thread = await client.threads.create(metadata={"values_test": label})
    thread_id = thread["thread_id"]
    await client.runs.wait(thread_id, "stress_test", input=_stress_input())
    state = await client.threads.get_state(thread_id)

    [searched] = await client.threads.search(metadata={"values_test": label})
    assert searched["values"] == state["values"]

    patched = await client.threads.update(thread_id, metadata={"label": "checked"})
    assert patched["values"] == state["values"]

    existing = await client.threads.create(thread_id=thread_id, if_exists="do_nothing")
    assert existing["values"] == state["values"]

    async with httpx.AsyncClient(timeout=30.0) as http:
        resp = await http.get(f"{settings.app.SERVER_URL}/threads")
    assert resp.status_code == 200
    [listed] = [t for t in resp.json()["threads"] if t["thread_id"] == thread_id]
    assert "values" not in listed


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_interrupts_are_keyed_by_task_id_and_clear_on_resume() -> None:
    client = get_e2e_client()
    thread = await client.threads.create()
    thread_id = thread["thread_id"]

    await client.runs.wait(thread_id, "subgraph_hitl_agent", input={"foo": "Test value."})

    interrupted = await client.threads.get(thread_id)
    elog("threads.get while interrupted", interrupted)
    state = await client.threads.get_state(thread_id)
    assert interrupted["status"] == "interrupted"
    assert interrupted["interrupts"] == {
        task["id"]: task["interrupts"] for task in state["tasks"] if task["interrupts"]
    }
    [task_interrupts] = interrupted["interrupts"].values()
    assert [i["value"] for i in task_interrupts] == ["Provide value:"]

    await client.runs.wait(thread_id, "subgraph_hitl_agent", command={"resume": " resumed"})

    resumed = await client.threads.get(thread_id)
    assert resumed["status"] == "idle"
    assert resumed["interrupts"] == {}
    assert resumed["values"]["foo"].endswith(" resumed")


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_failed_run_refreshes_values_to_its_last_checkpoint() -> None:
    client = get_e2e_client()
    thread = await client.threads.create()
    thread_id = thread["thread_id"]
    await client.runs.wait(thread_id, "stress_test", input=_stress_input())
    before = await client.threads.get(thread_id)

    # Step 2 checkpoints, step 3 raises: the cache must show the failed run's progress.
    run = await client.runs.create(thread_id, "stress_test", input=_stress_input(steps=3, fail=True))
    finished = await await_terminal_run(client, thread_id, run["run_id"])
    assert finished["status"] == "error"

    after = await client.threads.get(thread_id)
    elog("threads.get after failed run", after)
    state = await client.threads.get_state(thread_id)
    assert after["status"] == "error"
    assert after["values"] != before["values"]
    assert after["values"] == state["values"]
    assert after["values"]["step_count"] == 2


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_update_state_refreshes_thread_values() -> None:
    client = get_e2e_client()
    thread = await client.threads.create()
    thread_id = thread["thread_id"]
    await client.runs.wait(thread_id, "stress_test", input=_stress_input())

    await client.threads.update_state(thread_id, {"step_count": 42}, as_node="respond")

    fetched = await client.threads.get(thread_id)
    assert fetched["values"]["step_count"] == 42
