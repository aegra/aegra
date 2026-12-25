"""LangGraph-specific serialization"""

import json
from typing import Any

import structlog
from langchain_core.messages import BaseMessage

from aegra_api.core.serializers.base import SerializationError, Serializer
from aegra_api.core.serializers.general import GeneralSerializer

logger = structlog.getLogger(__name__)

_LANGCHAIN_MESSAGE_ROLES = frozenset(
    {"ai", "assistant", "developer", "function", "human", "remove", "system", "tool", "user"}
)


def _with_message_role(message: Any) -> Any:
    if isinstance(message, BaseMessage):
        message = message.model_dump()
    elif not isinstance(message, dict) or not {"content", "additional_kwargs", "response_metadata"} <= message.keys():
        return message

    if "role" in message or not isinstance(message_type := message.get("type"), str):
        return message
    return {**message, "role": message_type}


def _normalize_message(message: Any) -> Any:
    if (
        isinstance(message, dict)
        and "content" in message
        and isinstance(role := message.get("role"), str)
        and role == message.get("type")
        and role in _LANGCHAIN_MESSAGE_ROLES
    ):
        return {key: value for key, value in message.items() if key != "type"}
    return message


def normalize_messages(messages: Any) -> Any:
    """Avoid passing a mirrored type to LangChain as extra message metadata."""
    # add_messages accepts a bare message as well as a list.
    if isinstance(messages, list):
        return [_normalize_message(message) for message in messages]
    return _normalize_message(messages)


def normalize_message_roles(values: Any) -> Any:
    if not isinstance(values, dict) or "messages" not in values:
        return values
    return {**values, "messages": normalize_messages(values["messages"])}


def _messages_with_roles(messages: Any) -> Any:
    if isinstance(messages, (list, tuple)):
        return [_with_message_role(message) for message in messages]
    if isinstance(messages, dict) and isinstance(messages.get("$writes"), list):
        return {**messages, "$writes": [_messages_with_roles(write) for write in messages["$writes"]]}
    return _with_message_role(messages)


def with_message_roles(values: Any) -> Any:
    """Expose the roles of LangGraph messages in HTTP state and run results."""
    if not isinstance(values, dict) or "messages" not in values:
        return values
    messages = values["messages"]
    converted = _messages_with_roles(messages)
    if converted is messages:
        return values
    return {**values, "messages": converted}


class LangGraphSerializer(Serializer):
    """Handles serialization of LangGraph objects (tasks, interrupts, snapshots)"""

    def __init__(self):
        self.general_serializer = GeneralSerializer()

    def serialize(self, obj: Any) -> Any:
        """Main serialization entry point"""
        return json.loads(json.dumps(obj, default=self.general_serializer.serialize))

    def serialize_task(self, task: Any) -> dict[str, Any]:
        """Serialize a LangGraph task to ThreadTask format"""
        try:
            if hasattr(task, "id") and hasattr(task, "name"):
                # Proper task object
                task_dict = {
                    "id": getattr(task, "id", ""),
                    "name": getattr(task, "name", ""),
                    "error": getattr(task, "error", None),
                    "interrupts": [],
                    "checkpoint": None,
                    "state": getattr(task, "state", None),
                    "result": getattr(task, "result", None),
                }

                # Handle task interrupts
                if hasattr(task, "interrupts") and task.interrupts:
                    task_dict["interrupts"] = self.serialize(task.interrupts)

                return task_dict
            else:
                # Raw task data - serialize as-is but safely
                serialized_task = self.serialize(task)
                if isinstance(serialized_task, dict):
                    return serialized_task
                else:
                    raise SerializationError(
                        f"Task serialization resulted in non-dict: {type(serialized_task)}",
                        task.__class__.__name__,
                    )
        except Exception as e:
            if isinstance(e, SerializationError):
                raise
            raise SerializationError(f"Failed to serialize task: {str(e)}", task.__class__.__name__, e) from e

    def serialize_interrupt(self, interrupt: Any) -> dict[str, Any]:
        """Serialize a LangGraph interrupt"""
        try:
            return self.serialize(interrupt)
        except Exception as e:
            raise SerializationError(
                f"Failed to serialize interrupt: {str(e)}",
                interrupt.__class__.__name__,
                e,
            ) from e

    def extract_tasks_from_snapshot(self, snapshot: Any) -> list[dict[str, Any]]:
        """Extract and serialize tasks from a snapshot"""
        tasks = []

        if not (hasattr(snapshot, "tasks") and snapshot.tasks):
            return tasks

        for task in snapshot.tasks:
            try:
                serialized_task = self.serialize_task(task)
                tasks.append(serialized_task)
            except SerializationError as e:
                logger.warning(
                    f"Task serialization failed, skipping task: {e} "
                    f"(task_type={type(task).__name__}, task_id={getattr(task, 'id', 'unknown')})"
                )
                continue

        return tasks

    def extract_interrupts_from_snapshot(self, snapshot: Any) -> list[dict[str, Any]]:
        """Extract and serialize interrupts from a snapshot"""
        interrupts = []
        if hasattr(snapshot, "interrupts") and snapshot.interrupts:
            try:
                interrupts = self.serialize(snapshot.interrupts)
                if interrupts:
                    return interrupts
            except Exception as e:
                logger.warning(
                    f"Snapshot interrupt serialization failed: {e} (snapshot_type={type(snapshot).__name__})"
                )
        return interrupts if isinstance(interrupts, list) else []
