"""Unit tests for the POST /threads/search `extract` path parser and resolver."""

import time
from typing import Any

import pytest

from aegra_api.utils import json_path
from aegra_api.utils.json_path import (
    MAX_EXTRACT_PATH_LENGTH,
    MAX_EXTRACT_PATH_STEPS,
    ExtractPath,
    parse_extract_path,
    resolve_extract_path,
)

_SOURCES: dict[str, Any] = {
    "values": {
        "messages": [{"content": "first"}, {"content": "second", "tags": ["a", "b"]}],
        "count": 0,
        "nested": {"deep": {"leaf": "x"}},
    },
    "metadata": {"title": "hello", "graph-id": "agent"},
    "interrupts": {"0b5c-task": [{"value": "approve?", "id": "int-1"}]},
}


def _resolve(sources: dict[str, Any], path: str) -> Any:
    return resolve_extract_path(sources, parse_extract_path(path))


class TestParseExtractPath:
    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            ("values", ("values", [])),
            ("values.messages", ("values", ["messages"])),
            ("values.messages[0].content", ("values", ["messages", 0, "content"])),
            ("values.messages[-1]", ("values", ["messages", -1])),
            ("values.messages[1].tags[-2]", ("values", ["messages", 1, "tags", -2])),
            ("metadata.graph-id", ("metadata", ["graph-id"])),
            ("interrupts.0b5c-task[0].value", ("interrupts", ["0b5c-task", 0, "value"])),
        ],
    )
    def test_splits_root_keys_and_indexes(self, path: str, expected: tuple[str, list[str | int]]) -> None:
        assert parse_extract_path(path) == expected

    @pytest.mark.parametrize("path", ["config.configurable", "context.x", "user_id", "valuesx.a", "", ".values", "[0]"])
    def test_rejects_unknown_root(self, path: str) -> None:
        with pytest.raises(ValueError, match="must start with one of: values, metadata, interrupts"):
            parse_extract_path(path)

    @pytest.mark.parametrize(
        "path",
        ["values.", "values..a", "values.a.", "values[", "values.a[0", "values.a[x]", "values.a[1.5]", "values a"],
    )
    def test_rejects_malformed_syntax(self, path: str) -> None:
        with pytest.raises(ValueError, match="malformed"):
            parse_extract_path(path)

    @pytest.mark.parametrize(("path", "key"), [("values.a b", "a b"), ("values.a$b", "a$b"), ("values.é", "é")])
    def test_accepts_keys_with_any_character_but_dot_and_brackets(self, path: str, key: str) -> None:
        assert parse_extract_path(path) == ("values", [key])

    def test_accepts_a_path_at_the_length_limit(self) -> None:
        path = "values." + "k" * (MAX_EXTRACT_PATH_LENGTH - len("values."))

        assert parse_extract_path(path) == ("values", ["k" * (MAX_EXTRACT_PATH_LENGTH - len("values."))])

    def test_rejects_a_path_over_the_length_limit_without_echoing_it(self) -> None:
        path = "values." + "k" * MAX_EXTRACT_PATH_LENGTH

        with pytest.raises(ValueError, match=f"the limit is {MAX_EXTRACT_PATH_LENGTH}") as exc_info:
            parse_extract_path(path)
        assert path not in str(exc_info.value)

    def test_accepts_a_path_at_the_step_limit(self) -> None:
        path = "values" + ".a" * MAX_EXTRACT_PATH_STEPS

        assert parse_extract_path(path) == ("values", ["a"] * MAX_EXTRACT_PATH_STEPS)

    @pytest.mark.parametrize("step", [".a", "[0]"])
    def test_rejects_a_path_over_the_step_limit(self, step: str) -> None:
        path = "values" + step * (MAX_EXTRACT_PATH_STEPS + 1)

        with pytest.raises(ValueError, match=f"more than {MAX_EXTRACT_PATH_STEPS} steps"):
            parse_extract_path(path)

    def test_rejects_a_huge_path_fast(self) -> None:
        path = "metadata" + ".a" * 50_000

        started = time.perf_counter()
        with pytest.raises(ValueError, match="the limit is"):
            parse_extract_path(path)

        assert time.perf_counter() - started < 0.05


class TestResolveExtractPath:
    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            ("values.messages[0].content", "first"),
            ("values.messages[-1].content", "second"),
            ("values.messages[-1].tags[-1]", "b"),
            ("values.nested.deep.leaf", "x"),
            ("values.count", 0),
            ("metadata.graph-id", "agent"),
            ("interrupts.0b5c-task[0].value", "approve?"),
            ("values.nested", {"deep": {"leaf": "x"}}),
        ],
    )
    def test_reads_the_value_at_the_path(self, path: str, expected: Any) -> None:
        assert _resolve(_SOURCES, path) == expected

    @pytest.mark.parametrize(
        "path",
        [
            "values.missing",
            "values.messages[2]",
            "values.messages[-3]",
            "values.messages[99999999999999999999999]",
            "values.messages.content",
            "values.count[0]",
            "values.nested[0]",
            "values.messages[0].content.more",
            "metadata.title[0]",
        ],
    )
    def test_returns_none_when_the_path_does_not_resolve(self, path: str) -> None:
        assert _resolve(_SOURCES, path) is None

    @pytest.mark.parametrize("path", ["values._private", "values.__class__", "values.nested._deep", "interrupts._x[0]"])
    def test_keys_starting_with_underscore_never_resolve(self, path: str) -> None:
        sources = {"values": {"_private": 1, "__class__": 2, "nested": {"_deep": 3}}, "interrupts": {"_x": [4]}}

        assert _resolve(sources, path) is None

    def test_reads_keys_with_spaces_and_non_ascii(self) -> None:
        assert _resolve({"metadata": {"my key": 1, "é": 2}}, "metadata.my key") == 1
        assert _resolve({"metadata": {"my key": 1, "é": 2}}, "metadata.é") == 2

    def test_returns_none_when_the_root_is_null(self) -> None:
        assert _resolve({"values": None}, "values.messages[-1]") is None

    def test_reads_a_parsed_path_without_parsing_it_again(self, monkeypatch: pytest.MonkeyPatch) -> None:
        parsed = parse_extract_path("values.messages[-1].content")

        def fail_parse(path: str) -> ExtractPath:
            raise AssertionError(f"resolve parsed {path!r} again")

        monkeypatch.setattr(json_path, "parse_extract_path", fail_parse)

        assert resolve_extract_path(_SOURCES, parsed) == "second"
