import pytest

from aegra_api.models.threads import ThreadCheckpoint, ThreadHistoryRequest, ThreadState


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (["values.score", "next"], {"values": {"score": 0}, "next": []}),
        (["values.missing"], {"values": {}}),
        (["values", "values.score"], {"values": {"score": 0, "messages": ["hello"]}}),
    ],
)
def test_selected_channels_preserve_values(fields: list[str], expected: dict[str, object]) -> None:
    request = ThreadHistoryRequest.model_validate({"select": fields})
    state = ThreadState(values={"score": 0, "messages": ["hello"]}, checkpoint=ThreadCheckpoint())

    assert state.model_dump(include=request.state_field_include()) == expected


def test_empty_select_returns_the_complete_state() -> None:
    assert ThreadHistoryRequest(select=[]).state_field_include() is None
    assert ThreadHistoryRequest().state_field_include() is None
