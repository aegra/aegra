"""E2E: no key in a run's config or checkpoint can point the run at another user's thread.

LangGraph copies root config keys into `configurable` at graph start, so these run real graphs.
Run with: make e2e-auth  or  pytest -m auth_only
"""

import json
import uuid
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from aegra_api.settings import settings
from tests.e2e._utils import elog

# stress_test is deterministic and makes no LLM calls; the content also sets its delay and steps.
ASSISTANT_ID = "stress_test"


def _client(user_id: str) -> httpx.AsyncClient:
    headers = {"Authorization": f"Bearer mock-jwt-{user_id}-user-team1"}
    return httpx.AsyncClient(base_url=settings.app.SERVER_URL, headers=headers, timeout=60.0)


def _message(marker: str) -> dict[str, Any]:
    content = json.dumps({"delay": 0, "steps": 1, "marker": marker})
    return {"messages": [{"role": "human", "content": content}]}


def _markers(values: dict[str, Any]) -> list[str]:
    markers = []
    for message in values.get("messages", []):
        content = message.get("content", "")
        if "marker" in content and message.get("type") == "human":
            markers.append(json.loads(content)["marker"])
    return markers


async def _thread_with_private_message(alice: httpx.AsyncClient) -> str:
    created = await alice.post("/threads", json={})
    assert created.status_code == 200, created.text
    thread_id = created.json()["thread_id"]
    run = await alice.post(
        f"/threads/{thread_id}/runs/wait", json={"assistant_id": ASSISTANT_ID, "input": _message("ALICE-PRIVATE")}
    )
    assert run.status_code == 200, run.text
    return thread_id


@pytest.mark.e2e
@pytest.mark.auth_only
class TestRunConfigCannotRedirectThread:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("label", "config_for", "checkpoint_for"),
        [
            ("root thread_id", lambda a: {"thread_id": a}, lambda a: None),
            ("configurable thread_id", lambda a: {"configurable": {"thread_id": a}}, lambda a: None),
            ("checkpoint thread_id", lambda a: {}, lambda a: {"thread_id": a}),
        ],
    )
    async def test_run_on_own_thread_stays_on_own_thread(
        self,
        label: str,
        config_for: Callable[[str], dict[str, Any]],
        checkpoint_for: Callable[[str], dict[str, Any] | None],
    ) -> None:
        async with _client("alice") as alice, _client("bob") as bob:
            alice_thread = await _thread_with_private_message(alice)
            created = await bob.post("/threads", json={})
            bob_thread = created.json()["thread_id"]

            body: dict[str, Any] = {
                "assistant_id": ASSISTANT_ID,
                "input": _message("BOB"),
                "config": config_for(alice_thread),
            }
            if checkpoint_for(alice_thread) is not None:
                body["checkpoint"] = checkpoint_for(alice_thread)
            bob_run = await bob.post(f"/threads/{bob_thread}/runs/wait", json=body)
            alice_state = await alice.get(f"/threads/{alice_thread}/state")

        elog(f"Bob run with {label}", {"status": bob_run.status_code, "body": bob_run.json()})
        assert bob_run.status_code == 200, bob_run.text
        assert _markers(bob_run.json()) == ["BOB"]
        assert _markers(alice_state.json()["values"]) == ["ALICE-PRIVATE"]

    @pytest.mark.asyncio
    async def test_stateless_run_with_root_thread_id_does_not_reach_another_thread(self) -> None:
        async with _client("alice") as alice, _client("bob") as bob:
            alice_thread = await _thread_with_private_message(alice)
            bob_run = await bob.post(
                "/runs/wait",
                json={"assistant_id": ASSISTANT_ID, "input": _message("BOB"), "config": {"thread_id": alice_thread}},
            )
            alice_state = await alice.get(f"/threads/{alice_thread}/state")

        elog("Bob stateless run with root thread_id", {"status": bob_run.status_code, "body": bob_run.json()})
        assert bob_run.status_code == 200, bob_run.text
        assert _markers(bob_run.json()) == ["BOB"]
        assert _markers(alice_state.json()["values"]) == ["ALICE-PRIVATE"]

    @pytest.mark.asyncio
    async def test_root_thread_id_naming_an_unknown_thread_is_ignored(self) -> None:
        async with _client("bob") as bob:
            created = await bob.post("/threads", json={})
            bob_thread = created.json()["thread_id"]
            run = await bob.post(
                f"/threads/{bob_thread}/runs/wait",
                json={
                    "assistant_id": ASSISTANT_ID,
                    "input": _message("BOB"),
                    "config": {"thread_id": str(uuid.uuid4())},
                },
            )
            state = await bob.get(f"/threads/{bob_thread}/state")

        assert run.status_code == 200, run.text
        assert _markers(state.json()["values"]) == ["BOB"]


@pytest.mark.e2e
@pytest.mark.auth_only
class TestRunConfigCannotSpoofIdentity:
    @pytest.mark.asyncio
    async def test_checkpoint_metadata_keeps_the_server_identity(self) -> None:
        async with _client("bob") as bob:
            created = await bob.post("/threads", json={})
            bob_thread = created.json()["thread_id"]
            run = await bob.post(
                f"/threads/{bob_thread}/runs/wait",
                json={
                    "assistant_id": ASSISTANT_ID,
                    "input": _message("BOB"),
                    "config": {
                        "configurable": {"user_id": "alice", "langgraph_auth_user_id": "alice"},
                        "metadata": {"thread_id": "alice-thread", "user_id": "alice"},
                    },
                },
            )
            state = await bob.get(f"/threads/{bob_thread}/state")

        assert run.status_code == 200, run.text
        metadata = state.json()["metadata"]
        elog("Checkpoint metadata after a spoofed run", metadata)
        assert metadata["user_id"] == "bob"
        assert metadata["langgraph_auth_user_id"] == "bob"
        assert metadata.get("thread_id") != "alice-thread"

    @pytest.mark.asyncio
    async def test_request_authenticated_as_system_is_rejected(self) -> None:
        async with _client("system") as system:
            resp = await system.post("/assistants/search", json={})

        assert resp.status_code == 401


@pytest.mark.e2e
@pytest.mark.auth_only
async def test_client_cannot_disable_persistence_and_only_owner_can_edit_the_checkpoint() -> None:
    async with _client("alice") as alice, _client("bob") as bob:
        thread_id = (await alice.post("/threads", json={})).raise_for_status().json()["thread_id"]
        thread = f"/threads/{thread_id}"
        body = {
            "assistant_id": ASSISTANT_ID,
            "input": _message("ALICE"),
            "config": {"__pregel_checkpointer": "override", "configurable": {"__pregel_checkpointer": False}},
        }
        (await alice.post(f"{thread}/runs/wait", json=body)).raise_for_status()
        before = (await alice.get(f"{thread}/state")).raise_for_status().json()
        assert _markers(before["values"]) == ["ALICE"]

        edit = {"values": _message("EDIT"), "as_node": "respond"}
        assert (await bob.post(f"{thread}/state", json=edit)).status_code == 404
        assert (await alice.get(f"{thread}/state")).json() == before
        (await alice.post(f"{thread}/state", json=edit)).raise_for_status()
        after = (await alice.get(f"{thread}/state")).raise_for_status().json()

        assert after["checkpoint"]["checkpoint_id"] != before["checkpoint"]["checkpoint_id"]
        assert _markers(after["values"]) == ["ALICE", "EDIT"]
