"""E2E tests for handler filters keyed on real columns (#360).

Require an auth-enabled server (aegra.auth.json). Skipped by default.
Run with: make e2e-auth  or  pytest -m auth_only

The mock auth handlers narrow users with role "scoped": assistants search returns
{"graph_id": "agent", "metadata": {"team_id": ...}} and threads search returns
{"status": "idle", "metadata": {"team_id": ...}}. Each test uses a fresh team id
so rows from other tests never match.
"""

import asyncio
import json
import uuid
from typing import Any

import httpx
import pytest
from langgraph_sdk import get_client
from langgraph_sdk.client import LangGraphClient

from aegra_api.settings import settings
from tests.e2e._utils import await_terminal_run, elog


def get_server_url() -> str:
    """Return the base URL of the running server under test."""
    url = settings.app.SERVER_URL
    assert url is not None, "SERVER_URL is derived from HOST/PORT and is never None"
    return url


def auth_headers(user_id: str, *, role: str, team_id: str) -> dict[str, str]:
    return {"Authorization": f"Bearer mock-jwt-{user_id}-{role}-{team_id}"}


def sdk_client(user_id: str, *, role: str, team_id: str) -> LangGraphClient:
    return get_client(url=get_server_url(), headers=auth_headers(user_id, role=role, team_id=team_id))


async def seed_assistants(client: LangGraphClient, team_id: str, created: list[str]) -> tuple[str, str]:
    """Create one assistant on `agent` and one on `stress_test`, appending ids to `created`.

    Assistants are unique per (user, graph, config), so a per-team config keeps reruns from colliding.
    """
    config = {"tags": [team_id]}
    on_graph = await client.assistants.create(graph_id="agent", config=config, name=f"col-agent-{team_id}")
    created.append(on_graph["assistant_id"])
    off_graph = await client.assistants.create(graph_id="stress_test", config=config, name=f"col-stress-{team_id}")
    created.append(off_graph["assistant_id"])
    elog("Seeded assistants", {"agent": on_graph["assistant_id"], "stress_test": off_graph["assistant_id"]})
    return on_graph["assistant_id"], off_graph["assistant_id"]


async def delete_assistants(user_id: str, team_id: str, assistant_ids: list[str]) -> None:
    # The mock handler only lets role "admin" delete assistants; same identity, so same owner.
    admin = sdk_client(user_id, role="admin", team_id=team_id)
    for assistant_id in assistant_ids:
        await admin.assistants.delete(assistant_id)


async def delete_threads(client: LangGraphClient, thread_ids: list[str]) -> None:
    for thread_id in thread_ids:
        await client.threads.delete(thread_id)


async def wait_for_thread_status(client: LangGraphClient, thread_id: str, status: str) -> dict[str, Any]:
    """The thread status is written when the run finalizes; poll briefly for it."""
    thread = await client.threads.get(thread_id)
    for _ in range(40):
        if thread["status"] == status:
            return thread
        await asyncio.sleep(0.25)
        thread = await client.threads.get(thread_id)
    raise AssertionError(f"Thread {thread_id} did not reach status {status!r}, last={thread['status']!r}")


@pytest.mark.e2e
@pytest.mark.auth_only
class TestAssistantGraphIdHandlerFilter:
    """A handler returning {"graph_id": ...} filters the assistant graph_id column."""

    @pytest.mark.asyncio
    async def test_search_and_count_return_only_assistants_on_the_filtered_graph(self) -> None:
        team_id = f"t{uuid.uuid4().hex[:10]}"
        created: list[str] = []
        try:
            on_graph, _ = await seed_assistants(sdk_client("carol", role="scoped", team_id=team_id), team_id, created)

            headers = auth_headers("carol", role="scoped", team_id=team_id)
            async with httpx.AsyncClient(base_url=get_server_url(), headers=headers, timeout=30.0) as http:
                search = await http.post("/assistants/search", json={"limit": 100})
                count = await http.post("/assistants/count", json={})

            assert search.status_code == 200, search.text
            found = {a["assistant_id"]: a["graph_id"] for a in search.json()}
            elog("Scoped assistant search", found)
            assert found == {on_graph: "agent"}
            assert count.status_code == 200, count.text
            assert count.json() == 1
        finally:
            await delete_assistants("carol", team_id, created)

    @pytest.mark.asyncio
    async def test_unscoped_user_of_the_same_team_sees_both_graphs(self) -> None:
        """Control: the off-graph assistant is hidden by the handler filter, not by ownership."""
        team_id = f"t{uuid.uuid4().hex[:10]}"
        created: list[str] = []
        try:
            on_graph, off_graph = await seed_assistants(
                sdk_client("carol", role="scoped", team_id=team_id), team_id, created
            )

            headers = auth_headers("carol", role="user", team_id=team_id)
            async with httpx.AsyncClient(base_url=get_server_url(), headers=headers, timeout=30.0) as http:
                search = await http.post("/assistants/search", json={"metadata": {"team_id": team_id}, "limit": 100})

            assert search.status_code == 200, search.text
            assert {a["assistant_id"] for a in search.json()} == {on_graph, off_graph}
        finally:
            await delete_assistants("carol", team_id, created)


@pytest.mark.e2e
@pytest.mark.auth_only
class TestThreadStatusHandlerFilter:
    """A handler returning {"status": ...} filters the thread status column."""

    @staticmethod
    async def _seed_idle_and_errored_threads(client: LangGraphClient, created: list[str]) -> tuple[str, str]:
        idle = await client.threads.create()
        created.append(idle["thread_id"])
        errored = await client.threads.create()
        created.append(errored["thread_id"])
        failing_input = {
            "messages": [{"role": "human", "content": json.dumps({"delay": 0.1, "steps": 1, "fail": True})}]
        }
        run = await client.runs.create(errored["thread_id"], "stress_test", input=failing_input)
        await await_terminal_run(client, errored["thread_id"], run["run_id"], timeout=30.0)
        await wait_for_thread_status(client, errored["thread_id"], "error")
        elog("Seeded threads", {"idle": idle["thread_id"], "error": errored["thread_id"]})
        return idle["thread_id"], errored["thread_id"]

    @pytest.mark.asyncio
    async def test_search_and_list_return_only_threads_with_the_filtered_status(self) -> None:
        team_id = f"t{uuid.uuid4().hex[:10]}"
        client = sdk_client("dave", role="scoped", team_id=team_id)
        created: list[str] = []
        try:
            idle_id, errored_id = await self._seed_idle_and_errored_threads(client, created)

            headers = auth_headers("dave", role="scoped", team_id=team_id)
            async with httpx.AsyncClient(base_url=get_server_url(), headers=headers, timeout=30.0) as http:
                search = await http.post("/threads/search", json={"limit": 100})
                listing = await http.get("/threads")

            assert search.status_code == 200, search.text
            searched = {t["thread_id"]: t["status"] for t in search.json()}
            elog("Scoped thread search", searched)
            assert searched == {idle_id: "idle"}
            assert listing.status_code == 200, listing.text
            listed = {t["thread_id"] for t in listing.json()["threads"]}
            assert idle_id in listed
            assert errored_id not in listed
        finally:
            await delete_threads(client, created)

    @pytest.mark.asyncio
    async def test_unscoped_user_of_the_same_team_sees_both_statuses(self) -> None:
        """Control: the errored thread is hidden by the handler filter, not by ownership."""
        team_id = f"t{uuid.uuid4().hex[:10]}"
        client = sdk_client("dave", role="scoped", team_id=team_id)
        created: list[str] = []
        try:
            idle_id, errored_id = await self._seed_idle_and_errored_threads(client, created)

            headers = auth_headers("dave", role="user", team_id=team_id)
            async with httpx.AsyncClient(base_url=get_server_url(), headers=headers, timeout=30.0) as http:
                search = await http.post("/threads/search", json={"limit": 100})

            assert search.status_code == 200, search.text
            assert {t["thread_id"] for t in search.json()} == {idle_id, errored_id}
        finally:
            await delete_threads(client, created)
