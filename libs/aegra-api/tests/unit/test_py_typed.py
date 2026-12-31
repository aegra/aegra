"""PEP 561 typing marker checks for the aegra-api package."""

import shutil
import subprocess
import zipfile
from importlib.resources import files
from pathlib import Path


def test_py_typed_marker_is_present() -> None:
    """The package ships py.typed so mypy and pyright use its inline type hints."""
    assert files("aegra_api").joinpath("py.typed").is_file()


def test_wheel_ships_py_typed_marker(tmp_path: Path) -> None:
    """A built wheel carries the marker, not just the editable source tree."""
    uv = shutil.which("uv")
    assert uv is not None, "uv is required to build the package wheel"
    repo_root = Path(__file__).resolve().parents[4]
    subprocess.run(
        [uv, "build", "--package", "aegra-api", "--wheel", "--out-dir", str(tmp_path)],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(tmp_path.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as wheel:
        assert "aegra_api/py.typed" in wheel.namelist()
