"""Paths for the `extract` field of POST /threads/search: `root.key[0].key[-1]`, no wildcards."""

import re
from collections.abc import Mapping
from typing import Any

EXTRACT_ROOTS: tuple[str, ...] = ("values", "metadata", "interrupts")

_ROOT_RE = re.compile(r"[A-Za-z_]\w*")
_SEGMENT_RE = re.compile(r"\.([^.\[\]]+)|\[(-?\d+)\]")
# Digits and dashes too: interrupts are keyed by task ids, which are UUIDs.
_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")

PathSegment = str | int


def parse_extract_path(path: str) -> tuple[str, list[PathSegment]]:
    """Split a path into its root and its keys (str) and list indexes (int). Raises ValueError."""
    root_match = _ROOT_RE.match(path)
    root = root_match.group() if root_match else ""
    if root not in EXTRACT_ROOTS:
        raise ValueError(f"extract path {path!r} must start with one of: {', '.join(EXTRACT_ROOTS)}")

    segments: list[PathSegment] = []
    pos = len(root)
    while pos < len(path):
        match = _SEGMENT_RE.match(path, pos)
        if match is None:
            raise ValueError(f"extract path {path!r} is malformed at position {pos}; use .key and [index]")
        key, index = match.groups()
        if index is not None:
            segments.append(int(index))
        elif key.startswith("_"):
            raise ValueError(f"extract path {path!r} reads key {key!r}; keys starting with '_' are not allowed")
        elif not _KEY_RE.fullmatch(key):
            raise ValueError(f"extract path {path!r} has key {key!r}; keys may hold letters, digits, '_' and '-'")
        else:
            segments.append(key)
        pos = match.end()
    return root, segments


def resolve_extract_path(sources: Mapping[str, Any], path: str) -> Any:
    """Read a path from its root in `sources`; None when any step is missing or has the wrong type."""
    root, segments = parse_extract_path(path)
    current = sources.get(root)
    for segment in segments:
        if isinstance(segment, int):
            if not isinstance(current, list) or not -len(current) <= segment < len(current):
                return None
            current = current[segment]
        elif isinstance(current, Mapping) and segment in current:
            current = current[segment]
        else:
            return None
    return current
