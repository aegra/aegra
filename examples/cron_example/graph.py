"""Cron example graph — demonstrates scheduled execution with aegra crons.

This graph simulates a periodic task: it records the current time, a
counter of how many times it has run (derived from the message history), and
the display name of the user the run ran as.

Schedule examples:
  "* * * * *"     — every minute
  "*/5 * * * *"   — every 5 minutes
  "0 * * * *"     — every hour
  "0 9 * * *"     — every day at 9:00 UTC

To try it:
  1. Add "cron_example" to aegra.json graphs section.
  2. Create an assistant: POST /assistants {"graph_id": "cron_example"}
  3. Create a cron:     POST /runs/crons {
       "assistant_id": "<id>",
       "schedule": "* * * * *",
       "thread_id": "<optional — keep a persistent thread across runs>"
     }
  4. Each scheduled run appends a new "tick" message to the thread.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Annotated, Any

from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, add_messages


@dataclass
class State:
    messages: Annotated[Sequence[AnyMessage], add_messages] = field(default_factory=list)


def tick(state: State, config: RunnableConfig) -> dict[str, Any]:
    """Record a timestamped tick, the total run count, and who the run ran as."""
    run_number = len(state.messages) + 1
    now = datetime.now(UTC).isoformat()
    # The server always sets langgraph_auth_user; without an auth module a run's own config can set user_display_name.
    auth_user = config.get("configurable", {}).get("langgraph_auth_user")
    return {
        "messages": [
            AIMessage(
                content=f"Tick #{run_number} at {now}",
                additional_kwargs={
                    "run_number": run_number,
                    "timestamp": now,
                    "run_by": getattr(auth_user, "display_name", None),
                },
            )
        ]
    }


builder = StateGraph(State)
builder.add_node("tick", tick)
builder.set_entry_point("tick")
builder.set_finish_point("tick")

graph = builder.compile()
