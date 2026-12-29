"""Paths for the `extract` field of POST /threads/search: `root.key[0].key[-1]`, no wildcards."""

import re
from collections.abc import Mapping
from typing import Any

EXTRACT_ROOTS: tuple[str, ...] = ("values", "metadata", "interrupts")
# A search resolves every path on every returned row, so these bound the per-row work.
MAX_EXTRACT_PATH_LENGTH = 256
MAX_EXTRACT_PATH_STEPS = 32

_ROOT_RE = re.compile(r"[A-Za-z_]\w*")
_SEGMENT_RE = re.compile(r"\.([^.\[\]]+)|\[(-?\d+)\]")
PathSegment = str | int
ExtractPath = tuple[str, list[PathSegment]]


def parse_extract_path(path: str) -> ExtractPath:
    """Split a path into its root and its keys (str) and list indexes (int). Raises ValueError."""
    if len(path) > MAX_EXTRACT_PATH_LENGTH:
        raise ValueError(f"extract path is {len(path)} characters long; the limit is {MAX_EXTRACT_PATH_LENGTH}")
    root_match = _ROOT_RE.match(path)
    root = root_match.group() if root_match else ""
    if root not in EXTRACT_ROOTS:
        raise ValueError(f"extract path {path!r} must start with one of: {', '.join(EXTRACT_ROOTS)}")

    segments: list[PathSegment] = []
    pos = len(root)
    while pos < len(path):
        if len(segments) == MAX_EXTRACT_PATH_STEPS:
            raise ValueError(f"extract path {path!r} has more than {MAX_EXTRACT_PATH_STEPS} steps")
        match = _SEGMENT_RE.match(path, pos)
        if match is None:
            raise ValueError(f"extract path {path!r} is malformed at position {pos}; use .key and [index]")
        key, index = match.groups()
        if index is not None:
            segments.append(int(index))
        else:
            segments.append(key)
        pos = match.end()
    return root, segments


def resolve_extract_path(sources: Mapping[str, Any], path: ExtractPath) -> Any:
    """Read a parsed path from its root in `sources`; None when any step is missing or has the wrong type."""
    root, segments = path
    current = sources.get(root)
    for segment in segments:
        if isinstance(segment, int):
            if not isinstance(current, list) or not -len(current) <= segment < len(current):
                return None
            current = current[segment]
        # Keys starting with `_` never resolve; reading them as missing keeps one rule for unreachable keys.
        elif segment.startswith("_"):
            return None
        elif isinstance(current, Mapping) and segment in current:
            current = current[segment]
        else:
            return None
    return current
