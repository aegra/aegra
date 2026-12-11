import pytest

from aegra_api.models.threads import ThreadCheckpoint, ThreadHistoryRequest, ThreadState


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (["values.score", "next"], {"values": {"score": 0}, "next": []}),
        (["values.missing"], {"values": {}}),
        (["values.__all__"], {"values": {"__all__": 1}}),
        (["values", "values.score"], {"values": {"score": 0, "messages": ["hello"], "__all__": 1}}),
    ],
)
def test_selected_channels_preserve_values(fields: list[str], expected: dict[str, object]) -> None:
    request = ThreadHistoryRequest.model_validate({"select": fields})
    state = ThreadState(values={"score": 0, "messages": ["hello"], "__all__": 1}, checkpoint=ThreadCheckpoint())

    assert request.project_states([state]) == [expected]


def test_empty_select_returns_the_complete_state() -> None:
    state = ThreadState(values={"messages": ["hello"]}, checkpoint=ThreadCheckpoint())
    assert ThreadHistoryRequest(select=[]).project_states([state]) == [state.model_dump(mode="json")]
    assert ThreadHistoryRequest().project_states([state]) == [state.model_dump(mode="json")]
