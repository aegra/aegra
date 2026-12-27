"""NamespacePrefixes must match exactly like a prefix-by-prefix scan of the list."""

import random

import pytest

from aegra_api.services.event_streaming.namespaces import NamespacePrefixes

_PREFIX_SEGMENTS = ["a", "b", "a:1", "a:2", "b:1", "a:1:x", "", ":", ":1", "a:"]


def _scan_matches(namespace: list[str], prefix: list[str]) -> bool:
    """The matching rule, written for one prefix at a time."""
    if len(prefix) > len(namespace):
        return False
    for candidate, segment in zip(namespace, prefix, strict=False):
        if candidate == segment:
            continue
        if ":" in segment:
            return False
        if candidate.split(":", 1)[0] != segment:
            return False
    return True


def test_agrees_with_a_scan_of_the_list_on_random_inputs() -> None:
    rng = random.Random(7)
    outcomes: set[bool] = set()

    def path(max_length: int) -> list[str]:
        return [rng.choice(_PREFIX_SEGMENTS) for _ in range(rng.randint(0, max_length))]

    for _ in range(20_000):
        prefixes = [path(4) or ["a"] for _ in range(rng.randint(1, 6))]
        if rng.random() < 0.05:
            prefixes.append([])
        namespace = path(5)
        expected = any(_scan_matches(namespace, prefix) for prefix in prefixes)
        outcomes.add(expected)

        assert NamespacePrefixes(prefixes).matches(namespace) is expected, (prefixes, namespace)

    assert outcomes == {True, False}


@pytest.mark.parametrize(
    ("prefixes", "namespace", "expected"),
    [
        ([["a"]], ["a:1", "b:2"], True),
        ([["a:1"]], ["a:1"], True),
        ([["a:1"]], ["a:2"], False),
        ([["a:1"]], ["a"], False),
        ([["a", "b"]], ["a:1"], False),
        ([["a"]], ["ab"], False),
        ([["a:1", "x"], ["a", "b"]], ["a:1", "b:2"], True),
        ([[]], ["a:1"], True),
        ([["a"]], [], False),
        ([], ["a"], False),
    ],
)
def test_matches_literal_and_bare_node_segments(
    prefixes: list[list[str]], namespace: list[str], expected: bool
) -> None:
    assert NamespacePrefixes(prefixes).matches(namespace) is expected
