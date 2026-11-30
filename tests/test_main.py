"""Main file for unit tests."""

from __future__ import annotations

import topcode


def test_topcode() -> None:
    assert topcode.__version__ == '0.0.1'

if __name__ == '__main__':
    test_topcode()
