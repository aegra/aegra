"""E2E tests for cron job endpoints.

Covers all six SDK operations consumed by ``CronClient``:
    create (stateless), create_for_thread, update, delete, search, count.

Tests run against a live server (CRON_ENABLED is not required; the scheduler
is only needed for scheduled firing; most tests verify the CRUD API while
``test_cron_example_seconds_schedule_fires_on_live_scheduler`` exercises the
real scheduler when fast cron settings are enabled.
"""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx
import pytest

from aegra_api.settings import settings
from tests.e2e._utils import elog, get_e2e_client


def _extract_message_content(cron: dict) -> str | None:
    """Return the first message content stored in the cron payload, if present."""
    messages = cron.get("payload", {}).get("input", {}).get("messages", [])
    if not messages:
        return None
    return messages[0].get("content")


async def _find_cron_id_by_message(*, client, assistant_id: str, message: str) -> str:
    """Find exactly one cron for an assistant by its unique input marker."""
    crons = await client.crons.search(assistant_id=assistant_id)
    matches = [cron for cron in crons if _extract_message_content(cron) == message]
    assert len(matches) == 1
    return matches[0]["cron_id"]


async def _post_json(path: str, payload: dict[str, Any]) -> tuple[int, Any]:
    """POST JSON to the live server and return status + parsed body."""
    async with httpx.AsyncClient(base_url=settings.app.SERVER_URL, timeout=10.0) as client:
        response = await client.post(path, json=payload)
        try:
            body = response.json()
        except ValueError:
            body = {"text": response.text}
        return response.status_code, body


async def _create_cron_via_http(payload: dict[str, Any]) -> dict[str, Any]:
    """Create a cron with raw HTTP when the SDK surface lags behind the API."""
    status, body = await _post_json("/runs/crons", payload)
    assert status == 200, body
    return body


async def _create_thread_cron_via_http(thread_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Create a thread-bound cron with raw HTTP."""
    status, body = await _post_json(f"/threads/{thread_id}/runs/crons", payload)
    assert status == 200, body
    return body


async def _search_crons_via_http(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Search crons with raw HTTP so tests can use fields the SDK may not expose yet."""
    status, body = await _post_json("/runs/crons/search", payload)
    assert status == 200, body
    assert isinstance(body, list)
    return body


def _tick_count(state: dict[str, Any]) -> int:
    """Count cron_example tick messages in a thread state payload."""
    messages = state.get("values", {}).get("messages", [])
    count = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", "")
        if isinstance(content, str) and content.startswith("Tick #"):
            count += 1
    return count


async def _wait_for_tick_count(
    *,
    client: Any,
    thread_id: str,
    minimum: int,
    attempts: int = 30,
) -> dict[str, Any]:
    """Poll thread state until cron_example has produced enough ticks."""
    latest_state: dict[str, Any] = {}
    for _ in range(attempts):
        latest_state = await client.threads.get_state(thread_id=thread_id)
        if _tick_count(latest_state) >= minimum:
            return latest_state
        await asyncio.sleep(1)
    pytest.fail(f"Expected at least {minimum} cron_example ticks, saw {_tick_count(latest_state)}")


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_cron_accepts_graph_id_as_assistant_id() -> None:
    """Create a cron using a graph ID directly and verify default assistant resolution."""
    client = get_e2e_client()
    marker = f"cron-via-graph-id-{uuid4()}"

    cron_run = await client.crons.create(
        "agent",
        schedule="0 2 * * *",
        input={"messages": [{"role": "user", "content": marker}]},
    )
    elog("Cron.create (graph id)", cron_run)

    assert "run_id" in cron_run
    assert cron_run["assistant_id"] != "agent"

    crons = await client.crons.search(assistant_id="agent")
    matching = [
        cron
        for cron in crons
        if cron.get("payload", {}).get("input", {}).get("messages", [{}])[0].get("content") == marker
    ]
    assert len(matching) == 1
    cron_id = matching[0]["cron_id"]

    await client.crons.delete(cron_id)
    elog("Cron deleted", {"cron_id": cron_id})


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_cron_stateless_create_and_delete() -> None:
    """Create a stateless cron, verify the first Run is returned, then delete it."""
    client = get_e2e_client()
    marker = f"cron-stateless-{uuid4()}"

    assistant = await client.assistants.create(
        graph_id="agent",
        config={"tags": ["e2e-cron-stateless"]},
        if_exists="do_nothing",
    )
    assistant_id = assistant["assistant_id"]
    elog("Assistant", assistant)

    cron_run = await client.crons.create(
        assistant_id,
        schedule="0 3 * * *",  # 03:00 UTC every day — won't fire during test
        input={"messages": [{"role": "user", "content": marker}]},
    )
    elog("Cron.create (stateless)", cron_run)

    assert "run_id" in cron_run
    cron_id = await _find_cron_id_by_message(client=client, assistant_id=assistant_id, message=marker)

    await client.crons.delete(cron_id)
    elog("Cron deleted", {"cron_id": cron_id})


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_cron_disabled_create_returns_cron_without_first_run() -> None:
    """Creating with enabled=False persists the cron and suppresses the initial Run."""
    client = get_e2e_client()
    marker = f"cron-disabled-{uuid4()}"

    assistant = await client.assistants.create(
        graph_id="agent",
        config={"tags": ["e2e-cron-disabled"]},
        if_exists="do_nothing",
    )
    assistant_id = assistant["assistant_id"]

    created = await _create_cron_via_http(
        {
            "assistant_id": assistant_id,
            "schedule": "0 21 * * *",
            "enabled": False,
            "input": {"messages": [{"role": "user", "content": marker}]},
        }
    )
    elog("Cron.create disabled", created)

    assert "cron_id" in created
    assert "run_id" not in created
    assert created["enabled"] is False
    assert _extract_message_content(created) == marker

    await client.crons.delete(created["cron_id"])
    elog("Cron deleted", {"cron_id": created["cron_id"]})


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_cron_for_thread_create_and_delete() -> None:
    """Create a thread-bound cron, verify the Run is returned, then delete."""
    client = get_e2e_client()
    marker = f"cron-thread-{uuid4()}"

    assistant = await client.assistants.create(
        graph_id="agent",
        config={"tags": ["e2e-cron-thread"]},
        if_exists="do_nothing",
    )
    assistant_id = assistant["assistant_id"]

    thread = await client.threads.create()
    thread_id = thread["thread_id"]
    elog("Thread", thread)

    cron_run = await client.crons.create_for_thread(
        thread_id,
        assistant_id,
        schedule="0 4 * * *",  # 04:00 UTC every day
        input={"messages": [{"role": "user", "content": marker}]},
    )
    elog("Cron.create_for_thread", cron_run)

    assert "run_id" in cron_run
    cron_id = await _find_cron_id_by_message(client=client, assistant_id=assistant_id, message=marker)

    await client.crons.delete(cron_id)
    elog("Cron deleted", {"cron_id": cron_id})


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_thread_delete_cascades_thread_cron() -> None:
    """Deleting a thread removes its thread-bound crons through the real database FK."""
    client = get_e2e_client()
    marker = f"cron-cascade-{uuid4()}"

    assistant = await client.assistants.create(
        graph_id="agent",
        config={"tags": ["e2e-cron-cascade"]},
        if_exists="do_nothing",
    )
    assistant_id = assistant["assistant_id"]
    thread = await client.threads.create()
    thread_id = thread["thread_id"]

    created = await _create_thread_cron_via_http(
        thread_id,
        {
            "assistant_id": assistant_id,
            "schedule": "0 22 * * *",
            "enabled": False,
            "input": {"messages": [{"role": "user", "content": marker}]},
        },
    )
    cron_id = created["cron_id"]
    elog("Thread cron created", created)

    before = await _search_crons_via_http({"assistant_id": assistant_id, "thread_id": thread_id})
    assert {cron["cron_id"] for cron in before} == {cron_id}

    await client.threads.delete(thread_id)
    after = await _search_crons_via_http({"assistant_id": assistant_id, "thread_id": thread_id})
    elog("Thread cron search after thread delete", after)
    assert after == []


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_cron_search_and_count() -> None:
    """Create two crons, search and count them by assistant_id, then clean up."""
    client = get_e2e_client()
    marker_a = f"cron-search-a-{uuid4()}"
    marker_b = f"cron-search-b-{uuid4()}"

    assistant = await client.assistants.create(
        graph_id="agent",
        config={"tags": ["e2e-cron-search"]},
        if_exists="do_nothing",
    )
    assistant_id = assistant["assistant_id"]

    run_a = await client.crons.create(
        assistant_id,
        schedule="0 5 * * *",
        input={"messages": [{"role": "user", "content": marker_a}]},
    )
    run_b = await client.crons.create(
        assistant_id,
        schedule="0 6 * * *",
        input={"messages": [{"role": "user", "content": marker_b}]},
    )
    assert "run_id" in run_a
    assert "run_id" in run_b
    cron_id_a = await _find_cron_id_by_message(client=client, assistant_id=assistant_id, message=marker_a)
    cron_id_b = await _find_cron_id_by_message(client=client, assistant_id=assistant_id, message=marker_b)
    elog("Created crons", {"a": cron_id_a, "b": cron_id_b})

    try:
        # search
        crons = await client.crons.search(assistant_id=assistant_id)
        elog("Cron.search", crons)
        found_ids = {c["cron_id"] for c in crons}
        assert cron_id_a in found_ids
        assert cron_id_b in found_ids

        # count
        total = await client.crons.count(assistant_id=assistant_id)
        elog("Cron.count", total)
        assert total >= 2
    finally:
        await client.crons.delete(cron_id_a)
        await client.crons.delete(cron_id_b)


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_cron_search_and_count_filter_by_metadata() -> None:
    client = get_e2e_client()
    assistant = await client.assistants.create(
        graph_id="agent",
        config={"tags": ["e2e-cron-metadata-filter"]},
        if_exists="do_nothing",
    )
    assistant_id = assistant["assistant_id"]
    cron_ids: list[str] = []

    try:
        for schedule, team in (("0 11 * * *", "research"), ("0 12 * * *", "support")):
            created = await _create_cron_via_http(
                {
                    "assistant_id": assistant_id,
                    "schedule": schedule,
                    "enabled": False,
                    "metadata": {"team": team},
                    "input": {},
                }
            )
            cron_ids.append(created["cron_id"])

        filtered = await client.crons.search(
            assistant_id=assistant_id,
            metadata={"team": "research"},
        )
        assert {cron["cron_id"] for cron in filtered} == {cron_ids[0]}
        assert (
            await client.crons.count(
                assistant_id=assistant_id,
                metadata={"team": "research"},
            )
            == 1
        )
    finally:
        for cron_id in cron_ids:
            await client.crons.delete(cron_id)


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_cron_update() -> None:
    """Create a cron, update its schedule and enabled flag, verify the response."""
    client = get_e2e_client()
    marker = f"cron-update-{uuid4()}"

    assistant = await client.assistants.create(
        graph_id="agent",
        config={"tags": ["e2e-cron-update"]},
        if_exists="do_nothing",
    )
    assistant_id = assistant["assistant_id"]

    cron_run = await client.crons.create(
        assistant_id,
        schedule="0 7 * * *",
        input={"messages": [{"role": "user", "content": marker}]},
    )
    assert "run_id" in cron_run
    cron_id = await _find_cron_id_by_message(client=client, assistant_id=assistant_id, message=marker)
    elog("Created cron", {"cron_id": cron_id})

    try:
        updated = await client.crons.update(
            cron_id,
            schedule="0 8 * * *",
            enabled=False,
        )
        elog("Cron.update", updated)

        assert updated["cron_id"] == cron_id
        assert updated["schedule"] == "0 8 * * *"
        assert updated["enabled"] is False
    finally:
        await client.crons.delete(cron_id)


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_cron_create_and_update_interpret_naive_end_time_as_utc() -> None:
    client = get_e2e_client()
    first_end = datetime.now(UTC) + timedelta(days=7)
    second_end = first_end + timedelta(days=1)
    cron = await client.crons.create(
        "cron_example",
        schedule="0 6 * * *",
        input={"messages": [{"role": "user", "content": "cron-naive-end-time"}]},
        end_time=first_end.replace(tzinfo=None),
        enabled=False,
    )

    try:
        updated = await client.crons.update(cron["cron_id"], end_time=second_end.replace(tzinfo=None))
        stored = next(row for row in await client.crons.search(limit=100) if row["cron_id"] == cron["cron_id"])

        assert cron["end_time"] is not None
        assert updated["end_time"] is not None
        assert stored["end_time"] is not None
        assert datetime.fromisoformat(cron["end_time"]) == first_end
        assert datetime.fromisoformat(updated["end_time"]) == second_end
        assert datetime.fromisoformat(stored["end_time"]) == second_end
    finally:
        await client.crons.delete(cron["cron_id"])


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_cron_update_with_end_time_none_clears_it() -> None:
    """The SDK sends end_time: null for end_time=None; that clears the end time, and leaving it out keeps it."""
    client = get_e2e_client()
    assistant = await client.assistants.create(
        graph_id="agent",
        config={"tags": ["e2e-cron-end-time"]},
        if_exists="do_nothing",
    )
    assistant_id = assistant["assistant_id"]
    cron = await client.crons.create(
        assistant_id,
        schedule="0 6 * * *",
        input={"messages": [{"role": "user", "content": f"cron-end-time-{uuid4()}"}]},
        end_time=datetime.now(UTC) + timedelta(days=7),
        enabled=False,
    )
    elog("Cron.create with end_time", cron)

    try:
        kept = await client.crons.update(cron["cron_id"], schedule="0 9 * * *")
        cleared = await client.crons.update(cron["cron_id"], end_time=None)
        stored = [
            c
            for c in await client.crons.search(assistant_id=assistant_id, limit=100)
            if c["cron_id"] == cron["cron_id"]
        ]

        assert cron["end_time"] is not None
        assert kept["end_time"] == cron["end_time"]
        assert cleared["end_time"] is None
        assert stored[0]["end_time"] is None
    finally:
        await client.crons.delete(cron["cron_id"])


@pytest.mark.e2e
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"assistant_id": "missing", "schedule": "*/30 * * * * *"},
        {"assistant_id": "missing", "schedule": "0 1 * * *", "webhook": "file:///tmp/hook"},
        {"assistant_id": "missing", "schedule": "0 1 * * *", "end_time": "2000-01-01T00:00:00Z"},
    ],
)
async def test_cron_review_guards_reject_bad_http_requests(payload: dict[str, Any]) -> None:
    """New validation/feature gates reject bad requests before persistence."""
    if payload["schedule"].count(" ") == 5 and settings.cron.CRON_ALLOW_SECONDS_SCHEDULE:
        pytest.skip("seconds schedules are enabled in this environment")

    status, body = await _post_json("/runs/crons", payload)
    elog("Rejected cron create", {"status": status, "body": body})
    assert status == 422


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_cron_create_and_update_reject_empty_timezone() -> None:
    payload = {"assistant_id": "cron_example", "schedule": "0 9 * * *", "enabled": False, "input": {"messages": []}}
    cron = await _create_cron_via_http({**payload, "timezone": "UTC"})
    try:
        status, body = await _post_json("/runs/crons", {**payload, "timezone": ""})
        async with httpx.AsyncClient(base_url=settings.app.SERVER_URL, timeout=10.0) as client:
            updated = await client.patch(f"/runs/crons/{cron['cron_id']}", json={"timezone": ""})

        assert (status, updated.status_code) == (422, 422)
        assert body["message"].startswith("Invalid timezone:")
        assert updated.json()["message"].startswith("Invalid timezone:")
        crons = await get_e2e_client().crons.search(assistant_id=cron["assistant_id"])
        stored = next(row for row in crons if row["cron_id"] == cron["cron_id"])
        assert stored["payload"]["timezone"] == "UTC"
    finally:
        await get_e2e_client().crons.delete(cron["cron_id"])


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_cron_with_timezone() -> None:
    """Create a cron with an IANA timezone; verify the timezone is stored in payload."""
    client = get_e2e_client()
    marker = f"cron-timezone-{uuid4()}"

    assistant = await client.assistants.create(
        graph_id="agent",
        config={"tags": ["e2e-cron-timezone"]},
        if_exists="do_nothing",
    )
    assistant_id = assistant["assistant_id"]

    cron_run = await _create_cron_via_http(
        {
            "assistant_id": assistant_id,
            "schedule": "0 9 * * *",
            "timezone": "America/New_York",
            "input": {"messages": [{"role": "user", "content": marker}]},
        }
    )
    assert "run_id" in cron_run
    cron_id = await _find_cron_id_by_message(client=client, assistant_id=assistant_id, message=marker)
    elog("Created cron with timezone", {"cron_id": cron_id})

    try:
        # Verify via search
        crons = await client.crons.search(assistant_id=assistant_id)
        matching = [c for c in crons if c["cron_id"] == cron_id]
        assert len(matching) == 1
        stored_payload = matching[0].get("payload", {})
        elog("Stored payload", stored_payload)
        assert stored_payload.get("timezone") == "America/New_York"
    finally:
        await client.crons.delete(cron_id)


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_cron_example_seconds_schedule_fires_on_live_scheduler() -> None:
    """Run the documented cron_example graph through the real scheduler loop."""
    if not settings.cron.CRON_ALLOW_SECONDS_SCHEDULE:
        pytest.skip("requires CRON_ALLOW_SECONDS_SCHEDULE=true")
    if settings.cron.CRON_POLL_INTERVAL_SECONDS > 2:
        pytest.skip("requires CRON_POLL_INTERVAL_SECONDS<=2 for a fast smoke test")

    client = get_e2e_client()
    assistant = await client.assistants.create(
        graph_id="cron_example",
        config={"tags": ["e2e-cron-example-scheduler"]},
        if_exists="do_nothing",
    )
    assistant_id = assistant["assistant_id"]
    thread = await client.threads.create()
    thread_id = thread["thread_id"]
    cron_id: str | None = None

    try:
        cron_run = await _create_thread_cron_via_http(
            thread_id,
            {
                "assistant_id": assistant_id,
                "schedule": "*/5 * * * * *",
                "input": {"messages": []},
            },
        )
        cron_id = (await _search_crons_via_http({"assistant_id": assistant_id, "thread_id": thread_id}))[0]["cron_id"]
        elog("cron_example scheduled cron", {"cron_id": cron_id, "run": cron_run})

        await client.runs.join(thread_id, cron_run["run_id"])
        await _wait_for_tick_count(client=client, thread_id=thread_id, minimum=1, attempts=10)

        state = await _wait_for_tick_count(client=client, thread_id=thread_id, minimum=2, attempts=30)
        elog("cron_example state after scheduler fire", state)
        assert _tick_count(state) >= 2
    finally:
        if cron_id is not None:
            await client.crons.delete(cron_id)
        await client.threads.delete(thread_id)


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_cron_whose_runs_fail_still_advances_on_live_scheduler() -> None:
    """A failing cron left due sorts first in every batch and keeps all other crons from firing."""
    if not settings.cron.CRON_ALLOW_SECONDS_SCHEDULE:
        pytest.skip("requires CRON_ALLOW_SECONDS_SCHEDULE=true")
    if settings.cron.CRON_POLL_INTERVAL_SECONDS > 2:
        pytest.skip("requires CRON_POLL_INTERVAL_SECONDS<=2 for a fast smoke test")

    client = get_e2e_client()
    assistant = await client.assistants.create(
        graph_id="agent", config={"tags": ["e2e-cron-failing"]}, if_exists="do_nothing"
    )
    assistant_id = assistant["assistant_id"]
    # A disabled create skips run setup, so a config the run path rejects is stored.
    cron = await _create_cron_via_http(
        {
            "assistant_id": assistant_id,
            "schedule": "*/2 * * * * *",
            "input": {"messages": [{"role": "user", "content": f"cron-failing-{uuid4()}"}]},
            "config": {"configurable": "not-a-mapping"},
            "enabled": False,
        }
    )
    cron_id = cron["cron_id"]

    try:
        enabled = await client.crons.update(cron_id, enabled=True)
        seen = {enabled["next_run_date"]}
        for _ in range(20):
            await asyncio.sleep(1)
            current = next(
                c for c in await _search_crons_via_http({"assistant_id": assistant_id}) if c["cron_id"] == cron_id
            )
            seen.add(current["next_run_date"])
            if len(seen) >= 3:
                break
        elog("failing cron next_run_date values", sorted(seen))
        assert len(seen) >= 3
    finally:
        await client.crons.delete(cron_id)
