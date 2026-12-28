"""ThreadSearchRequest validation for ids, values, select and extract."""

from typing import get_args

import pytest
from langgraph_sdk.schema import ThreadSelectField as SdkThreadSelectField
from pydantic import ValidationError

from aegra_api.models.threads import (
    MAX_EXTRACT_ALIAS_LENGTH,
    MAX_EXTRACT_PATHS,
    Thread,
    ThreadSearchRequest,
    ThreadSelectField,
)
from aegra_api.utils.json_path import MAX_EXTRACT_PATH_LENGTH, MAX_EXTRACT_PATH_STEPS

# The SDK also offers these, but Aegra keeps thread config and context off search results.
_SDK_FIELDS_AEGRA_REJECTS = {"config", "context"}


class TestSelect:
    def test_omitted_select_is_none(self) -> None:
        assert ThreadSearchRequest().select is None

    def test_accepts_the_deepagents_task_check_fields(self) -> None:
        request = ThreadSearchRequest(select=["thread_id", "status", "interrupts"])

        assert request.select == ["thread_id", "status", "interrupts"]

    def test_drops_duplicate_fields_and_keeps_order(self) -> None:
        request = ThreadSearchRequest(select=["status", "thread_id", "status"])

        assert request.select == ["status", "thread_id"]

    @pytest.mark.parametrize("field", ["user_id", "config", "context", "extracted", "values_json", "nope", ""])
    def test_rejects_fields_that_are_not_selectable(self, field: str) -> None:
        with pytest.raises(ValidationError, match="Input should be 'thread_id'"):
            ThreadSearchRequest(select=["thread_id", field])

    def test_empty_select_returns_every_field(self) -> None:
        assert ThreadSearchRequest(select=[]).select is None

    def test_empty_ids_filter_nothing(self) -> None:
        assert ThreadSearchRequest(ids=[]).ids is None

    def test_select_fields_are_every_thread_field_but_the_owner(self) -> None:
        assert set(get_args(ThreadSelectField)) == set(Thread.model_fields) - {"user_id"}

    def test_every_sdk_select_field_is_selectable_or_rejected_on_purpose(self) -> None:
        sdk_fields = set(get_args(SdkThreadSelectField))

        assert sdk_fields - set(get_args(ThreadSelectField)) == _SDK_FIELDS_AEGRA_REJECTS


class TestExtract:
    def test_accepts_the_deepagents_last_message_path(self) -> None:
        request = ThreadSearchRequest(extract={"last_message": "values.messages[-1]"})

        assert request.extract == {"last_message": "values.messages[-1]"}

    def test_accepts_the_maximum_number_of_paths(self) -> None:
        extract = {f"a{i}": f"values.k{i}" for i in range(MAX_EXTRACT_PATHS)}

        assert ThreadSearchRequest(extract=extract).extract == extract

    def test_rejects_more_than_the_maximum_number_of_paths(self) -> None:
        extract = {f"a{i}": f"values.k{i}" for i in range(MAX_EXTRACT_PATHS + 1)}

        with pytest.raises(ValidationError, match=f"at most {MAX_EXTRACT_PATHS} paths"):
            ThreadSearchRequest(extract=extract)

    @pytest.mark.parametrize("alias", ["", "1st", "last-message", "last message", "a.b", "é"])
    def test_rejects_aliases_that_are_not_identifiers(self, alias: str) -> None:
        with pytest.raises(ValidationError, match="must match"):
            ThreadSearchRequest(extract={alias: "values.a"})

    @pytest.mark.parametrize(
        "alias", ["thread_id", "status", "values", "interrupts", "metadata", "user_id", "extracted", "config"]
    )
    def test_rejects_aliases_that_name_a_thread_field(self, alias: str) -> None:
        with pytest.raises(ValidationError, match="is a thread field name"):
            ThreadSearchRequest(extract={alias: "values.a"})

    @pytest.mark.parametrize("path", ["config.configurable.thread_id", "context.user", "created_at"])
    def test_rejects_roots_other_than_values_metadata_and_interrupts(self, path: str) -> None:
        with pytest.raises(ValidationError, match="must start with one of"):
            ThreadSearchRequest(extract={"a": path})

    def test_accepts_private_keys_which_read_as_null(self) -> None:
        assert ThreadSearchRequest(extract={"a": "values.__dict__"}).extract == {"a": "values.__dict__"}

    def test_rejects_a_non_string_path(self) -> None:
        with pytest.raises(ValidationError):
            ThreadSearchRequest.model_validate({"extract": {"a": 1}})

    def test_accepts_an_alias_at_the_length_limit(self) -> None:
        alias = "a" * MAX_EXTRACT_ALIAS_LENGTH

        assert ThreadSearchRequest(extract={alias: "values.a"}).extract == {alias: "values.a"}

    def test_rejects_an_alias_over_the_length_limit(self) -> None:
        with pytest.raises(ValidationError, match=f"the limit is {MAX_EXTRACT_ALIAS_LENGTH}"):
            ThreadSearchRequest(extract={"a" * (MAX_EXTRACT_ALIAS_LENGTH + 1): "values.a"})

    def test_rejects_a_path_over_the_length_limit(self) -> None:
        with pytest.raises(ValidationError, match=f"the limit is {MAX_EXTRACT_PATH_LENGTH}"):
            ThreadSearchRequest(extract={"a": "values." + "k" * MAX_EXTRACT_PATH_LENGTH})

    def test_rejects_a_path_over_the_step_limit(self) -> None:
        with pytest.raises(ValidationError, match=f"more than {MAX_EXTRACT_PATH_STEPS} steps"):
            ThreadSearchRequest(extract={"a": "values" + "[0]" * (MAX_EXTRACT_PATH_STEPS + 1)})


class TestFilters:
    def test_ids_and_values_default_to_no_filter(self) -> None:
        request = ThreadSearchRequest()

        assert request.ids is None
        assert request.values is None

    def test_rejects_values_that_are_not_an_object(self) -> None:
        with pytest.raises(ValidationError):
            ThreadSearchRequest.model_validate({"values": ["a"]})

    def test_rejects_ids_that_are_not_a_list(self) -> None:
        with pytest.raises(ValidationError):
            ThreadSearchRequest.model_validate({"ids": "thread-1"})
