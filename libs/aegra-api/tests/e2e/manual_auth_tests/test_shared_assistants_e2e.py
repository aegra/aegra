"""E2E tests for auth.assistant_access "handler": the auth handler decides who reads and runs an assistant.

Claim under test:
  With examples/team_assistants_auth_example.py, members of a team read, search, run and
  schedule each other's assistants, other teams get 404, only the owner updates or deletes,
  built-in assistants stay visible, and a cron on a teammate's assistant keeps firing.

⚠️ MANUAL TESTS - they need a server started with this config (save it as aegra.shared.json):

    {
      "dependencies": ["./examples"],
      "graphs": {"stress_test": "./examples/stress_test/graph.py:graph"},
      "auth": {"path": "./examples/team_assistants_auth_example.py:auth", "assistant_access": "handler"}
    }

    AEGRA_CONFIG=aegra.shared.json AUTH_TYPE=custom \
      uv run --package aegra-api uvicorn aegra_api.main:app --host 127.0.0.1 --port 2026

The firing test also needs CRON_ALLOW_SECONDS_SCHEDULE=true and CRON_POLL_INTERVAL_SECONDS=1
on both the server and the test process.

Run:
    pytest tests/e2e/manual_auth_tests/test_shared_assistants_e2e.py -v -m manual_auth
"""

import asyncio
import json
import uuid
from typing import Any

import httpx
import pytest

from aegra_api.settings import settings
from tests.e2e._utils import elog

RUN_INPUT: dict[str, Any] = {"messages": [{"role": "user", "content": json.dumps({"delay": 0, "steps": 1})}]}


def get_server_url() -> str:
    url = settings.app.SERVER_URL
    assert url is not None, "SERVER_URL is derived from HOST/PORT and is never None"
    return url


def auth_headers(user_id: str, team_id: str, role: str = "user") -> dict[str, str]:
    return {"Authorization": f"Bearer mock-jwt-{user_id}-{role}-{team_id}"}


ALICE = auth_headers("alice", "red")
BOB = auth_headers("bob", "red")
CAROL = auth_headers("carol", "blue")


async def _alice_creates(http: httpx.AsyncClient) -> tuple[str, str]:
    tag = f"shared-{uuid.uuid4()}"
    response = await http.post(
        "/assistants",
        headers=ALICE,
        json={"graph_id": "stress_test", "name": tag, "config": {"tags": [tag]}, "context": {"note": tag}},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["metadata"]["team_id"] == "red"
    return body["assistant_id"], tag


@pytest.mark.e2e
@pytest.mark.manual_auth
class TestTeamSharedAssistants:
    @pytest.mark.asyncio
    async def test_teammate_reads_searches_and_counts_it(self) -> None:
        async with httpx.AsyncClient(base_url=get_server_url(), timeout=30.0) as http:
            assistant_id, tag = await _alice_creates(http)

            got = await http.get(f"/assistants/{assistant_id}", headers=BOB)
            schemas = await http.get(f"/assistants/{assistant_id}/schemas", headers=BOB)
            graph = await http.get(f"/assistants/{assistant_id}/graph", headers=BOB)
            versions = await http.post(f"/assistants/{assistant_id}/versions", headers=BOB, json={})
            search = await http.post("/assistants/search", headers=BOB, json={"name": tag})
            count = await http.post("/assistants/count", headers=BOB, json={"name": tag})

        elog("Teammate reads", {"get": got.status_code, "search": search.text, "count": count.text})
        assert got.status_code == 200, got.text
        assert got.json()["user_id"] == "alice"
        assert got.json()["context"] == {"note": tag}
        assert schemas.status_code == 200, schemas.text
        assert graph.status_code == 200, graph.text
        assert versions.status_code == 200, versions.text
        assert [a["assistant_id"] for a in search.json()] == [assistant_id]
        assert count.json() == 1

    @pytest.mark.asyncio
    async def test_teammate_runs_it_on_threads_they_own(self) -> None:
        async with httpx.AsyncClient(base_url=get_server_url(), timeout=60.0) as http:
            assistant_id, _ = await _alice_creates(http)

            stateless = await http.post(
                "/runs/wait", headers=BOB, json={"assistant_id": assistant_id, "input": RUN_INPUT}
            )
            thread = await http.post("/threads", headers=BOB, json={})
            thread_id = thread.json()["thread_id"]
            stateful = await http.post(
                f"/threads/{thread_id}/runs/wait", headers=BOB, json={"assistant_id": assistant_id, "input": RUN_INPUT}
            )
            owner_view = await http.get(f"/threads/{thread_id}", headers=ALICE)

        assert stateless.status_code == 200, stateless.text
        assert stateful.status_code == 200, stateful.text
        assert stateful.json()["step_count"] == 1
        assert owner_view.status_code == 404, "the assistant's owner must not gain the teammate's thread"

    @pytest.mark.asyncio
    async def test_teammate_schedules_a_cron_on_it(self) -> None:
        async with httpx.AsyncClient(base_url=get_server_url(), timeout=30.0) as http:
            assistant_id, _ = await _alice_creates(http)

            created = await http.post(
                "/runs/crons",
                headers=BOB,
                json={"assistant_id": assistant_id, "schedule": "0 0 1 1 *", "input": RUN_INPUT, "enabled": False},
            )
            assert created.status_code == 200, created.text
            cron = created.json()
            enabled = await http.patch(f"/runs/crons/{cron['cron_id']}", headers=BOB, json={"enabled": True})
            deleted = await http.delete(f"/runs/crons/{cron['cron_id']}", headers=BOB)

        assert cron["assistant_id"] == assistant_id
        assert cron["user_id"] == "bob"
        assert enabled.status_code == 200, enabled.text
        assert deleted.status_code == 204

    @pytest.mark.asyncio
    async def test_other_team_gets_404_everywhere(self) -> None:
        async with httpx.AsyncClient(base_url=get_server_url(), timeout=30.0) as http:
            assistant_id, tag = await _alice_creates(http)

            reads = {
                "get": await http.get(f"/assistants/{assistant_id}", headers=CAROL),
                "versions": await http.post(f"/assistants/{assistant_id}/versions", headers=CAROL, json={}),
                "run": await http.post(
                    "/runs/wait", headers=CAROL, json={"assistant_id": assistant_id, "input": RUN_INPUT}
                ),
                "cron": await http.post(
                    "/runs/crons",
                    headers=CAROL,
                    json={"assistant_id": assistant_id, "schedule": "0 0 1 1 *", "input": RUN_INPUT, "enabled": False},
                ),
            }
            search = await http.post("/assistants/search", headers=CAROL, json={"name": tag})

        for name, response in reads.items():
            assert response.status_code == 404, f"{name}: {response.status_code} {response.text}"
        assert search.json() == []

    @pytest.mark.asyncio
    async def test_caller_cannot_pass_an_assistant_off_as_built_in(self) -> None:
        tag = f"posing-{uuid.uuid4()}"
        async with httpx.AsyncClient(base_url=get_server_url(), timeout=30.0) as http:
            created = await http.post(
                "/assistants",
                headers=CAROL,
                json={
                    "graph_id": "stress_test",
                    "name": tag,
                    "config": {"tags": [tag]},
                    "metadata": {"created_by": "system", "team_id": "red"},
                },
            )
            assert created.status_code == 200, created.text
            assistant_id = created.json()["assistant_id"]
            got = await http.get(f"/assistants/{assistant_id}", headers=BOB)
            search = await http.post("/assistants/search", headers=BOB, json={"name": tag})

        assert created.json()["metadata"] == {"created_by": "carol", "team_id": "blue"}
        assert got.status_code == 404, got.text
        assert search.json() == []

    @pytest.mark.asyncio
    async def test_only_the_owner_updates_deletes_or_sets_latest(self) -> None:
        async with httpx.AsyncClient(base_url=get_server_url(), timeout=30.0) as http:
            assistant_id, tag = await _alice_creates(http)

            patch = await http.patch(f"/assistants/{assistant_id}", headers=BOB, json={"name": "taken"})
            latest = await http.post(f"/assistants/{assistant_id}/latest", headers=BOB, json={"version": 1})
            delete = await http.delete(f"/assistants/{assistant_id}", headers=BOB)
            after = await http.get(f"/assistants/{assistant_id}", headers=ALICE)
            owner_patch = await http.patch(f"/assistants/{assistant_id}", headers=ALICE, json={"name": f"{tag}-2"})

        assert (patch.status_code, latest.status_code, delete.status_code) == (404, 404, 404)
        assert after.json()["name"] == tag
        assert owner_patch.status_code == 200, owner_patch.text

    @pytest.mark.asyncio
    async def test_built_in_assistant_stays_visible_through_the_handler(self) -> None:
        async with httpx.AsyncClient(base_url=get_server_url(), timeout=30.0) as http:
            search = await http.post(
                "/assistants/search",
                headers=CAROL,
                json={"graph_id": "stress_test", "metadata": {"created_by": "system"}},
            )

        assert search.status_code == 200
        assert "system" in [a["user_id"] for a in search.json()]

    @pytest.mark.asyncio
    async def test_cron_on_a_teammates_assistant_fires(self) -> None:
        if not settings.cron.CRON_ALLOW_SECONDS_SCHEDULE or settings.cron.CRON_POLL_INTERVAL_SECONDS > 2:
            pytest.skip("requires CRON_ALLOW_SECONDS_SCHEDULE=true and CRON_POLL_INTERVAL_SECONDS<=2")

        async with httpx.AsyncClient(base_url=get_server_url(), timeout=30.0) as http:
            assistant_id, _ = await _alice_creates(http)
            thread_id = (await http.post("/threads", headers=BOB, json={})).json()["thread_id"]
            cron_id: str | None = None
            try:
                created = await http.post(
                    f"/threads/{thread_id}/runs/crons",
                    headers=BOB,
                    json={"assistant_id": assistant_id, "schedule": "*/5 * * * * *", "input": RUN_INPUT},
                )
                assert created.status_code == 200, created.text
                search = await http.post("/runs/crons/search", headers=BOB, json={"thread_id": thread_id})
                cron_id = search.json()[0]["cron_id"]
                runs: list[dict[str, Any]] = []
                for _ in range(30):
                    runs = (await http.get(f"/threads/{thread_id}/runs", headers=BOB)).json()
                    if len(runs) >= 2:
                        break
                    await asyncio.sleep(1)
            finally:
                if cron_id is not None:
                    await http.delete(f"/runs/crons/{cron_id}", headers=BOB)
                await http.delete(f"/threads/{thread_id}", headers=BOB)

        elog("Runs fired on the teammate's thread", [{"run_id": r["run_id"], "status": r["status"]} for r in runs])
        assert len(runs) >= 2, "the scheduler did not fire the cron on the shared assistant"
        assert {r["assistant_id"] for r in runs} == {assistant_id}
