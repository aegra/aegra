"""PEP 561 typing marker checks for the aegra-api package."""

from importlib.resources import files


def test_py_typed_marker_is_present() -> None:
    """The package ships py.typed so mypy and pyright use its inline type hints."""
    assert files("aegra_api").joinpath("py.typed").is_file()
