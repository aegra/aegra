"""E2E: clients that leave a live stream must not use up the server's Redis connection pool.

Set REDIS_MAX_CONNECTIONS to the same small value for the server and this process to keep it quick.
"""

import asyncio
import json
from typing import Any

import httpx
import pytest

from aegra_api.settings import settings
from tests.e2e._utils import elog, get_e2e_client

_BATCH_SIZE = 5
_EXTRA_DISCONNECTS = 10
# Longer than the end-of-run check, so the client leaves while the server waits for events.
_IDLE_SECONDS = 0.7


def _run_input(delay: float) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": json.dumps({"delay": delay, "steps": 1})}]}


async def _open_stream_and_leave(
    http: httpx.AsyncClient, method: str, path: str, body: dict[str, Any] | None, *, idle_seconds: float
) -> None:
    async with http.stream(method, path, json=body) as response:
        assert response.status_code == 200
        await anext(response.aiter_lines())
        await asyncio.sleep(idle_seconds)


@pytest.mark.e2e
@pytest.mark.prod_only
@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["v1", "v2"])
async def test_run_completes_after_more_stream_disconnects_than_redis_connections(protocol: str) -> None:
    client = get_e2e_client()
    thread_id = (await client.threads.create())["thread_id"]
    long_run = await client.runs.create(thread_id=thread_id, assistant_id="stress_test", input=_run_input(600))

    if protocol == "v1":
        method, path, body = "GET", f"/threads/{thread_id}/runs/{long_run['run_id']}/stream", None
    else:
        method, path, body = "POST", f"/threads/{thread_id}/stream/events", {"channels": ["lifecycle"]}

    disconnects = settings.redis.REDIS_MAX_CONNECTIONS + _EXTRA_DISCONNECTS
    try:
        async with httpx.AsyncClient(base_url=str(settings.app.SERVER_URL), timeout=30.0) as http:
            for start in range(0, disconnects, _BATCH_SIZE):
                batch = range(start, min(start + _BATCH_SIZE, disconnects))
                await asyncio.gather(
                    *[
                        _open_stream_and_leave(http, method, path, body, idle_seconds=_IDLE_SECONDS * (i % 2))
                        for i in batch
                    ]
                )

        other_thread_id = (await client.threads.create())["thread_id"]
        run = await client.runs.create(thread_id=other_thread_id, assistant_id="stress_test", input=_run_input(0))
        await client.runs.join(other_thread_id, run["run_id"])
        finished = await client.runs.get(other_thread_id, run["run_id"])
        elog("Run after disconnects", {"disconnects": disconnects, "run": finished})
        assert finished["status"] == "success"
    finally:
        # A fresh client: a 500 above leaves a dead connection whose error would hide the real failure.
        await get_e2e_client().runs.cancel(thread_id, long_run["run_id"])
