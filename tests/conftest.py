"""Shared data for the tests of `topcode`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# Side of the square grid used by `grid` and `bump`.
SIDE: int = 5


@pytest.fixture
def mixed() -> pd.DataFrame:
    """Returns rows with numeric, categorical, boolean, and datetime columns.

    Returns:
        A frame of 200 rows with a few missing values.

    """
    generator = np.random.default_rng(0)
    rows = 200
    frame = pd.DataFrame(
        generator.normal(size = (rows, 6)),
        columns = [f'n{index}' for index in range(6)])
    frame['n1'] = 2 * frame['n0'] + generator.normal(scale = 0.1, size = rows)
    frame['group'] = generator.choice(['a', 'b', 'c'], size = rows)
    frame['flag'] = generator.random(rows) > 0.5
    frame['when'] = pd.Timestamp('2020-01-01') + pd.to_timedelta(
        generator.integers(0, 1000, rows),
        unit = 'D')
    frame.loc[[3, 7], 'n4'] = np.nan
    frame.loc[5, 'group'] = None
    return frame


@pytest.fixture
def labels(mixed: pd.DataFrame) -> pd.Series:
    """Returns a binary label for each row of `mixed`.

    Args:
        mixed: the mixed rows.

    Returns:
        1 where `n0 + n2` is positive, else 0.

    """
    return (mixed['n0'] + mixed['n2'] > 0).astype(int)


@pytest.fixture
def grid() -> dict[str, tuple[float, float]]:
    """Returns a layout that places the columns on a square grid.

    Returns:
        Mapping from each column name ("g<row>_<column>") to its place.

    """
    return {
        f'g{row}_{column}': (float(column), float(row))
        for row in range(SIDE)
        for column in range(SIDE)}


@pytest.fixture
def bump(grid: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Returns rows over the grid: a flat row, a bump, and noise.

    Args:
        grid: the grid layout.

    Returns:
        A frame whose first row is all 0, whose second is a single smooth
            bump in the middle of the grid, and whose other rows are noise.

    """
    generator = np.random.default_rng(1)
    places = np.array(list(grid.values()))
    middle = (SIDE - 1) / 2
    distance = ((places - middle) ** 2).sum(axis = 1)
    rows = [np.zeros(len(places)), 3 * np.exp(-distance / 2)]
    rows.extend(generator.normal(size = (30, len(places))))
    return pd.DataFrame(np.array(rows), columns = list(grid))
