"""E2E tests for the default auth.assistant_access mode, "owner".

Claim under test:
  Without auth.assistant_access, an assistant a user creates is readable and runnable by that
  user alone, even when the auth handler allows everything (jwt_mock_auth_example's global
  handler returns True). The built-in assistants stay readable by everyone.

Require an auth-enabled server. See README.md for setup.
Run with: make e2e-auth  or  pytest -m auth_only
"""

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


def get_auth_headers(user_id: str, role: str = "user", team_id: str = "team1") -> dict[str, str]:
    return {"Authorization": f"Bearer mock-jwt-{user_id}-{role}-{team_id}"}


async def _create_assistant(http: httpx.AsyncClient, owner: str) -> str:
    tag = f"owner-mode-{uuid.uuid4()}"
    response = await http.post(
        "/assistants",
        headers=get_auth_headers(owner),
        json={"graph_id": "stress_test", "name": tag, "config": {"tags": [tag]}},
    )
    assert response.status_code == 200, response.text
    return response.json()["assistant_id"]


@pytest.mark.e2e
@pytest.mark.auth_only
class TestOwnerModeKeepsAssistantsWithTheirOwner:
    """A teammate who did not create the assistant cannot read, run or schedule it."""

    @pytest.mark.asyncio
    async def test_teammate_gets_404_on_every_read_and_run(self) -> None:
        async with httpx.AsyncClient(base_url=get_server_url(), timeout=60.0) as http:
            assistant_id = await _create_assistant(http, "alice")
            bob = get_auth_headers("bob")

            owner_run = await http.post(
                "/runs/wait", headers=get_auth_headers("alice"), json={"assistant_id": assistant_id, "input": RUN_INPUT}
            )
            assert owner_run.status_code == 200, f"the owner's own run failed: {owner_run.text}"

            reads = {
                "get": await http.get(f"/assistants/{assistant_id}", headers=bob),
                "schemas": await http.get(f"/assistants/{assistant_id}/schemas", headers=bob),
                "graph": await http.get(f"/assistants/{assistant_id}/graph", headers=bob),
                "versions": await http.post(f"/assistants/{assistant_id}/versions", headers=bob, json={}),
                "run": await http.post(
                    "/runs/wait", headers=bob, json={"assistant_id": assistant_id, "input": RUN_INPUT}
                ),
                "cron": await http.post(
                    "/runs/crons",
                    headers=bob,
                    json={"assistant_id": assistant_id, "schedule": "0 0 1 1 *", "input": RUN_INPUT, "enabled": False},
                ),
            }
            search = await http.post("/assistants/search", headers=bob, json={"graph_id": "stress_test", "limit": 100})

        elog("Owner mode: teammate reads", {name: r.status_code for name, r in reads.items()})
        for name, response in reads.items():
            assert response.status_code == 404, f"{name}: {response.status_code} {response.text}"
        assert search.status_code == 200
        assert assistant_id not in {a["assistant_id"] for a in search.json()}

    @pytest.mark.asyncio
    async def test_teammate_cannot_update_or_delete(self) -> None:
        async with httpx.AsyncClient(base_url=get_server_url(), timeout=30.0) as http:
            assistant_id = await _create_assistant(http, "alice")
            bob_admin = get_auth_headers("bob", role="admin")

            patch = await http.patch(f"/assistants/{assistant_id}", headers=bob_admin, json={"name": "taken"})
            delete = await http.delete(f"/assistants/{assistant_id}", headers=bob_admin)
            still_there = await http.get(f"/assistants/{assistant_id}", headers=get_auth_headers("alice"))

        assert patch.status_code == 404, patch.text
        assert delete.status_code == 404, delete.text
        assert still_there.status_code == 200
        assert still_there.json()["name"] != "taken"

    @pytest.mark.asyncio
    async def test_built_in_assistant_stays_visible_to_every_user(self) -> None:
        async with httpx.AsyncClient(base_url=get_server_url(), timeout=30.0) as http:
            search = await http.post(
                "/assistants/search",
                headers=get_auth_headers("bob"),
                json={"graph_id": "stress_test", "metadata": {"created_by": "system"}},
            )

        assert search.status_code == 200
        assert [a["user_id"] for a in search.json()] == ["system"]
