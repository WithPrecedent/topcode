"""Tests of the package's metadata and public names."""

from __future__ import annotations

import topcode


def test_version() -> None:
    """Tests the version of the package."""
    assert topcode.__version__ == '0.0.1'


def test_public_names() -> None:
    """Tests that every name in `__all__` can be imported."""
    for name in topcode.__all__:
        assert hasattr(topcode, name)
