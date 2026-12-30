"""Windows tray app and CLI to manage and launch local LLM servers."""

from __future__ import annotations

import tomllib
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path


def app_version() -> str:
    """Return the package version (pyproject.toml in a source checkout, else installed metadata)."""
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    try:
        with open(pyproject, "rb") as f:
            return str(tomllib.load(f)["project"]["version"])
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        pass
    try:
        return _pkg_version("llama-launcher")
    except PackageNotFoundError:
        return "unknown"


__version__ = app_version()
