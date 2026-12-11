"""Test fixture graph for the pre-emption E2E tests (tests/e2e/test_runs/test_preemption_serialization_e2e.py).

No LLM calls. One node records when it starts, is cancelled and exits in the store, so a test can
check that a pre-empted run had exited before its replacement entered the graph. It can also hold
its cancellation until the test releases it, to keep a pre-empted run alive on purpose.

Input:
  {"messages": [{"role": "user", "content": "<JSON>"}]} where the JSON is
  {"delay": 60, "namespace": [...], "label": "A", "hold_cancellation": true}
"""

import asyncio
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any

from langchain_core.messages import AnyMessage
from langgraph.config import get_store
from langgraph.graph import StateGraph, add_messages
from langgraph.store.base import BaseStore

logger = logging.getLogger(__name__)

_RELEASE_TIMEOUT_SECONDS = 60


@dataclass
class State:
    messages: Annotated[Sequence[AnyMessage], add_messages] = field(default_factory=list)


async def _hold_cancellation(store: BaseStore, namespace: tuple[str, ...]) -> None:
    """Keep the task alive after its cancel until the test writes ``release``."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _RELEASE_TIMEOUT_SECONDS
    while loop.time() < deadline:
        try:
            if await store.aget(namespace, "release") is not None:
                return
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            # The worker heartbeat may cancel a second time; the caller re-raises after release.
            logger.info("Deferring repeated cancellation until the test releases the probe")
    raise TimeoutError(f"Cancellation probe was not released within {_RELEASE_TIMEOUT_SECONDS} seconds")


async def probe(state: State) -> dict[str, Any]:
    config = json.loads(state.messages[-1].content)
    store = get_store()
    namespace = tuple(config["namespace"])
    label = config["label"]
    predecessor_exited = await store.aget(namespace, "A.exited")
    await store.aput(namespace, f"{label}.started", {"predecessor_exited": predecessor_exited is not None})
    try:
        await asyncio.sleep(float(config.get("delay", 0)))
    except asyncio.CancelledError:
        await store.aput(namespace, f"{label}.cancelling", {"seen": True})
        if config.get("hold_cancellation"):
            await _hold_cancellation(store, namespace)
        raise
    finally:
        await store.aput(namespace, f"{label}.exited", {"seen": True})
    return {}


builder = StateGraph(State)
builder.add_node("probe", probe)
builder.set_entry_point("probe")
builder.set_finish_point("probe")

graph = builder.compile()
