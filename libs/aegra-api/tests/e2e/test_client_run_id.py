import asyncio
from collections.abc import AsyncIterator
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import pytest
from pydantic import TypeAdapter

from aegra_api.models import Assistant, Run, Thread
from aegra_api.settings import settings
from tests.e2e._utils import elog


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    url = settings.app.SERVER_URL
    assert isinstance(url, str), "Configure SERVER_URL for the local test server"
    if urlsplit(url).hostname not in {"localhost", "127.0.0.1", "0.0.0.0"}:
        pytest.skip("Client-run-ID qualification requires a local test server")
    async with httpx.AsyncClient(base_url=url, timeout=30) as value:
        yield value


async def create_thread(client: httpx.AsyncClient) -> Thread:
    response = await client.post("/threads", json={})
    response.raise_for_status()
    return Thread.model_validate(response.json())


async def assistant_id(client: httpx.AsyncClient) -> str:
    response = await client.post("/assistants/search", json={"limit": 1})
    response.raise_for_status()
    assistants = TypeAdapter(list[Assistant]).validate_python(response.json())
    assert assistants, "The test server needs a registered assistant"
    return assistants[0].assistant_id


async def cleanup(client: httpx.AsyncClient, thread_id: str, run_id: str | None) -> None:
    if run_id is not None:
        try:
            response = await client.post(f"/threads/{thread_id}/runs/{run_id}/cancel", params={"wait": 1})
            response.raise_for_status()
        except httpx.HTTPError as error:
            elog("Run cleanup failed", {"error_type": type(error).__name__})
    try:
        response = await client.delete(f"/threads/{thread_id}")
        response.raise_for_status()
    except httpx.HTTPError as error:
        elog("Thread cleanup failed", {"error_type": type(error).__name__})


@pytest.mark.e2e
async def test_client_run_id_is_preserved_and_cannot_be_reused_across_threads(client: httpx.AsyncClient) -> None:
    first = await create_thread(client)
    second = await create_thread(client)
    run_id = str(uuid4())
    try:
        body = {
            "assistant_id": await assistant_id(client),
            "run_id": run_id,
            "input": {"messages": [{"type": "human", "content": "No execution: pause before every node."}]},
            "interrupt_before": ["*"],
        }
        response = await client.post(f"/threads/{first.thread_id}/runs", json=body)
        response.raise_for_status()
        run = Run.model_validate(response.json())
        assert run.run_id == run_id
        for thread_id in [first.thread_id, second.thread_id]:
            duplicate = await client.post(f"/threads/{thread_id}/runs", json=body)
            assert duplicate.status_code == 409
        original = await client.get(f"/threads/{first.thread_id}/runs/{run_id}")
        original.raise_for_status()
        assert Run.model_validate(original.json()).thread_id == first.thread_id
    finally:
        await cleanup(client, first.thread_id, run_id)
        await cleanup(client, second.thread_id, None)


@pytest.mark.e2e
async def test_concurrent_client_id_creates_only_one_run(client: httpx.AsyncClient) -> None:
    thread = await create_thread(client)
    run_id = str(uuid4())
    try:
        body = {
            "assistant_id": await assistant_id(client),
            "run_id": run_id,
            "input": {"messages": [{"type": "human", "content": "No execution: pause before every node."}]},
            "interrupt_before": ["*"],
        }
        path = f"/threads/{thread.thread_id}/runs"
        responses = await asyncio.gather(client.post(path, json=body), client.post(path, json=body))
        assert sorted(response.status_code for response in responses) == [200, 409]
        response = await client.get(path)
        response.raise_for_status()
        runs = TypeAdapter(list[Run]).validate_python(response.json())
        assert [run.run_id for run in runs] == [run_id]
    finally:
        await cleanup(client, thread.thread_id, run_id)
