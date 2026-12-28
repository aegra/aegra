"""Limits on the namespaces of POST /threads/{thread_id}/stream/events."""

import pytest
from pydantic import ValidationError

from aegra_api.models.event_streaming import (
    MAX_NAMESPACE_SEGMENT_LENGTH,
    MAX_NAMESPACE_SEGMENTS,
    MAX_STREAM_NAMESPACES,
    EventStreamRequest,
)


@pytest.mark.parametrize(
    "namespaces",
    [
        [],
        [[]],
        [["x"]] * MAX_STREAM_NAMESPACES,
        [["x"] * MAX_NAMESPACE_SEGMENTS],
        [["x" * MAX_NAMESPACE_SEGMENT_LENGTH]],
    ],
    ids=["no-prefix", "empty-prefix", "count", "segments", "segment-length"],
)
def test_accepts_namespaces_up_to_each_limit_unchanged(namespaces: list[list[str]]) -> None:
    request = EventStreamRequest(channels=["values"], namespaces=namespaces)

    assert request.namespaces == namespaces


@pytest.mark.parametrize(
    ("namespaces", "message"),
    [
        ([["x"]] * (MAX_STREAM_NAMESPACES + 1), f"at most {MAX_STREAM_NAMESPACES} items"),
        ([["x"] * (MAX_NAMESPACE_SEGMENTS + 1)], f"at most {MAX_NAMESPACE_SEGMENTS} items"),
        ([["x" * (MAX_NAMESPACE_SEGMENT_LENGTH + 1)]], f"at most {MAX_NAMESPACE_SEGMENT_LENGTH} characters"),
    ],
    ids=["count", "segments", "segment-length"],
)
def test_rejects_namespaces_over_a_limit(namespaces: list[list[str]], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        EventStreamRequest(channels=["values"], namespaces=namespaces)
