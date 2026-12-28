"""E2E: POST /threads/search with ids, values, select and extract, as deepagents' check_async_task calls it."""

import asyncio
import json
from typing import Any
from uuid import uuid4

import pytest

from tests.e2e._utils import elog, get_e2e_client

# deepagents >= 0.7.45 reads a subagent thread with exactly this query in check_async_task.
_DEEPAGENTS_TASK_CHECK: dict[str, Any] = {
    "select": ["thread_id", "status", "interrupts"],
    "extract": {"last_message": "values.messages[-1]"},
}


def _stress_input(steps: int = 1) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": json.dumps({"steps": steps, "delay": 0})}]}


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_deepagents_task_check_reads_status_and_last_message() -> None:
    client = get_e2e_client()
    thread = await client.threads.create()
    thread_id = thread["thread_id"]
    await client.runs.wait(thread_id, "stress_test", input=_stress_input())
    state = await client.threads.get_state(thread_id)

    found = await client.threads.search(ids=[thread_id], limit=1, **_DEEPAGENTS_TASK_CHECK)
    elog("deepagents task check", found)

    assert found == [
        {
            "thread_id": thread_id,
            "status": "idle",
            "interrupts": {},
            "extracted": {"last_message": state["values"]["messages"][-1]},
        }
    ]
    assert json.loads(found[0]["extracted"]["last_message"]["content"])["status"] == "completed"


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_deepagents_status_check_returns_only_the_selected_fields() -> None:
    client = get_e2e_client()
    thread = await client.threads.create()

    found = await client.threads.search(ids=[thread["thread_id"]], limit=1, select=["thread_id", "status"])

    assert found == [{"thread_id": thread["thread_id"], "status": "idle"}]


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_task_check_on_an_interrupted_thread_reads_the_interrupt() -> None:
    client = get_e2e_client()
    thread = await client.threads.create()
    thread_id = thread["thread_id"]
    await client.runs.wait(thread_id, "subgraph_hitl_agent", input={"foo": "Test value."})

    [checked] = await client.threads.search(ids=[thread_id], limit=1, **_DEEPAGENTS_TASK_CHECK)
    elog("task check while interrupted", checked)
    assert checked["status"] == "interrupted"
    [task_id] = checked["interrupts"]
    assert [i["value"] for i in checked["interrupts"][task_id]] == ["Provide value:"]

    [extracted] = await client.threads.search(
        ids=[thread_id],
        select=["thread_id"],
        extract={"question": f"interrupts.{task_id}[0].value", "missing": f"interrupts.{task_id}[1].value"},
    )
    assert extracted == {"thread_id": thread_id, "extracted": {"question": "Provide value:", "missing": None}}


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_ids_and_values_filter_the_search() -> None:
    client = get_e2e_client()
    label = str(uuid4())
    one = await client.threads.create(metadata={"select_extract_test": label})
    three = await client.threads.create(metadata={"select_extract_test": label})
    await client.threads.create(metadata={"select_extract_test": label})
    await client.runs.wait(one["thread_id"], "stress_test", input=_stress_input(steps=1))
    await client.runs.wait(three["thread_id"], "stress_test", input=_stress_input(steps=3))

    by_ids = await client.threads.search(ids=[one["thread_id"], three["thread_id"]], select=["thread_id"])
    assert {t["thread_id"] for t in by_ids} == {one["thread_id"], three["thread_id"]}

    by_values = await client.threads.search(
        metadata={"select_extract_test": label},
        values={"step_count": 3},
        select=["thread_id"],
        extract={"steps": "values.step_count", "label": "metadata.select_extract_test"},
    )
    # `other` never ran, so its null values match no filter.
    assert by_values == [{"thread_id": three["thread_id"], "extracted": {"steps": 3, "label": label}}]


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_select_keeps_sort_and_pagination() -> None:
    client = get_e2e_client()
    label = str(uuid4())
    created: list[str] = []
    for _ in range(3):
        created.append((await client.threads.create(metadata={"select_page_test": label}))["thread_id"])
        # Distinct created_at, so the thread_id tie-break never reorders the pages.
        await asyncio.sleep(0.1)

    pages = [
        await client.threads.search(
            metadata={"select_page_test": label},
            select=["thread_id"],
            sort_by="created_at",
            sort_order="asc",
            limit=2,
            offset=offset,
        )
        for offset in (0, 2)
    ]

    assert [[t["thread_id"] for t in page] for page in pages] == [created[:2], created[2:]]
