"""Subgraph namespace include-list for the Agent Protocol v2 event stream."""

from __future__ import annotations

from collections.abc import Iterable, Sequence


class _PrefixNode:
    __slots__ = ("children", "is_end")

    def __init__(self) -> None:
        self.children: dict[str, _PrefixNode] = {}
        self.is_end: bool = False


class NamespacePrefixes:
    """Prefix tree over a client's ``namespaces``, so a match walks the event's path, not the list.

    Subgraph segments carry a runtime task id (``node:<uuid>``). A prefix segment
    with a ``:`` matches literally; one without also matches the bare node name.
    """

    def __init__(self, prefixes: Iterable[Sequence[str]]) -> None:
        self._root = _PrefixNode()
        for prefix in prefixes:
            node = self._root
            for segment in prefix:
                child = node.children.get(segment)
                if child is None:
                    child = node.children[segment] = _PrefixNode()
                node = child
            node.is_end = True

    def matches(self, namespace: Sequence[str]) -> bool:
        """True if *namespace* starts with any of the prefixes."""
        if self._root.is_end:
            return True
        # Both spellings of a segment can lead somewhere, so more than one branch may stay live.
        nodes = [self._root]
        for segment in namespace:
            spellings = {segment, segment.split(":", 1)[0]}
            nodes = [node.children[name] for node in nodes for name in spellings if name in node.children]
            if any(node.is_end for node in nodes):
                return True
            if not nodes:
                return False
        return False
