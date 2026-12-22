"""Tests for the aegra-cli package metadata."""

import tomllib
from pathlib import Path

PYPROJECT: Path = Path(__file__).parents[1] / "pyproject.toml"


def test_mcp_extra_leaves_version_to_core_dependency() -> None:
    """A second pin can disagree with the core one and make the extra uninstallable."""
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]

    assert project["optional-dependencies"]["mcp"] == ["aegra-api[mcp]"]
    assert any(dep.startswith("aegra-api~=") for dep in project["dependencies"])
