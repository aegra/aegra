import json

import pytest

from tests.e2e._utils import elog, get_e2e_client


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_thread_state_and_run_output_expose_message_roles() -> None:
    client = get_e2e_client()
    assistant = await client.assistants.create(graph_id="stress_test", if_exists="do_nothing")
    thread = await client.threads.create()
    thread_id = thread["thread_id"]
    content = json.dumps({"delay": 0, "steps": 1})
    output = await client.runs.wait(
        thread_id,
        assistant["assistant_id"],
        input={"messages": [{"role": "human", "content": content}]},
    )
    elog("Runs.wait", output)
    state = await client.threads.get_state(thread_id)
    elog("Threads.get_state", state)
    cached = await client.threads.get(thread_id)
    elog("Threads.get", cached)
    history = await client.threads.get_history(thread_id, limit=1)
    elog("Threads.get_history", history)
    runs = await client.runs.list(thread_id, limit=1)
    elog("Runs.list", runs)
    selected_runs = await client.runs.list(thread_id, limit=1, select=["output"])
    elog("Runs.list with output selected", selected_runs)

    run = runs[0]
    selected_run = selected_runs[0]

    assert run["output"] is not None
    for values in (
        cached["values"],
        state["values"],
        history[0]["values"],
        output,
        run["output"],
        selected_run["output"],
    ):
        human, ai = values["messages"]
        assert human["role"] == human["type"] == "human"
        assert human["content"] == content
        assert ai["role"] == ai["type"] == "ai"

    human = state["values"]["messages"][0]
    compact_message = {key: human[key] for key in ("id", "role", "type", "content")}
    updated = await client.runs.wait(
        thread_id,
        assistant["assistant_id"],
        command={"update": {"messages": [compact_message]}, "goto": "respond"},
    )

    elog("Runs.wait after command update", updated)
    updated_human = updated["messages"][0]
    assert updated_human["id"] == human["id"]
    assert updated_human["additional_kwargs"] == human["additional_kwargs"]

    await client.threads.update_state(thread_id, {"messages": compact_message}, as_node="respond")
    refreshed = await client.threads.get_state(thread_id)
    elog("Threads.get_state after update", refreshed)
    assert refreshed["values"]["messages"][0]["additional_kwargs"] == human["additional_kwargs"]

    full_history = await client.threads.get_history(thread_id, limit=20)
    elog("Threads.get_history after update", full_history)
    results = [
        task["result"]
        for entry in full_history
        for task in entry["tasks"]
        if task["name"] == "respond" and task.get("result")
    ]
    assert results
    for result in results:
        messages = result["messages"] if isinstance(result["messages"], list) else [result["messages"]]
        assert all(message["role"] == message["type"] == "ai" for message in messages)
