"""Unit tests for the POST /threads/search `extract` path parser and resolver."""

from typing import Any

import pytest

from aegra_api.utils.json_path import parse_extract_path, resolve_extract_path

_SOURCES: dict[str, Any] = {
    "values": {
        "messages": [{"content": "first"}, {"content": "second", "tags": ["a", "b"]}],
        "count": 0,
        "nested": {"deep": {"leaf": "x"}},
    },
    "metadata": {"title": "hello", "graph-id": "agent"},
    "interrupts": {"0b5c-task": [{"value": "approve?", "id": "int-1"}]},
}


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
        assert resolve_extract_path(_SOURCES, path) == expected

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
        assert resolve_extract_path(_SOURCES, path) is None

    @pytest.mark.parametrize("path", ["values._private", "values.__class__", "values.nested._deep", "interrupts._x[0]"])
    def test_keys_starting_with_underscore_never_resolve(self, path: str) -> None:
        sources = {"values": {"_private": 1, "__class__": 2, "nested": {"_deep": 3}}, "interrupts": {"_x": [4]}}

        assert resolve_extract_path(sources, path) is None

    def test_reads_keys_with_spaces_and_non_ascii(self) -> None:
        assert resolve_extract_path({"metadata": {"my key": 1, "é": 2}}, "metadata.my key") == 1
        assert resolve_extract_path({"metadata": {"my key": 1, "é": 2}}, "metadata.é") == 2

    def test_returns_none_when_the_root_is_null(self) -> None:
        assert resolve_extract_path({"values": None}, "values.messages[-1]") is None

    def test_rejects_an_invalid_path(self) -> None:
        with pytest.raises(ValueError, match="must start with"):
            resolve_extract_path(_SOURCES, "config.configurable")
