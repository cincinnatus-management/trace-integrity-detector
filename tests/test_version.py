"""Package version must be consistent: pyproject.toml == trace_integrity_detector.__version__.

Catches a release whose artifacts internally claim a different version than the tag
(the 1.0.0/v1.0.0 release shipped with this risk). Offline; no inference server needed.
"""

from __future__ import annotations

import re
from pathlib import Path

import trace_integrity_detector

ROOT = Path(__file__).resolve().parent.parent


def _pyproject_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    assert m, "pyproject.toml has no [project] version"
    return m.group(1)


def test_pyproject_version_matches_package_dunder_version() -> None:
    assert _pyproject_version() == trace_integrity_detector.__version__


def test_version_is_pep440() -> None:
    v = trace_integrity_detector.__version__
    assert re.fullmatch(r"\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?", v), v
