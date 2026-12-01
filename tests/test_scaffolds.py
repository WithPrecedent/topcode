"""Tests of `topcode.Scaffold`."""

from __future__ import annotations

import numpy as np
import pytest

import topcode


def _random_heights(columns: int = 9) -> np.ndarray:
    """Returns random heights with some correlated columns.

    Args:
        columns: number of columns.

    Returns:
        Array of 100 rows.

    """
    generator = np.random.default_rng(2)
    values = generator.normal(size = (100, columns))
    values[:, 1] = values[:, 0] + generator.normal(scale = 0.2, size = 100)
    return values


def test_learned_scaffold() -> None:
    """Tests the structure of a scaffold learned from heights."""
    values = _random_heights()
    names = [f'c{index}' for index in range(values.shape[1])]
    scaffold = topcode.Scaffold.from_heights(values, names)
    assert np.unique(scaffold.triangles).size == len(names)
    assert np.median(scaffold.lengths) == pytest.approx(1.0)
    corners = scaffold.coordinates[scaffold.triangles]
    first = corners[:, 1] - corners[:, 0]
    second = corners[:, 2] - corners[:, 0]
    signed = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    assert np.all(signed >= 0)
    assert np.allclose(scaffold.laplacian.sum(axis = 1), 0.0)
    # Euler's formula for a triangulated disk.
    vertices, edges = len(names), len(scaffold.edges)
    assert vertices - edges + len(scaffold.triangles) == 1


def test_associated_columns_sit_close() -> None:
    """Tests that strongly associated columns are placed near each other."""
    values = _random_heights()
    names = [f'c{index}' for index in range(values.shape[1])]
    scaffold = topcode.Scaffold.from_heights(values, names)
    places = scaffold.coordinates
    gaps = np.linalg.norm(places[:, None] - places[None, :], axis = 2)
    np.fill_diagonal(gaps, np.inf)
    assert np.argmin(gaps[0]) == 1


def test_three_columns() -> None:
    """Tests that 3 columns make a single triangle."""
    values = _random_heights(3)
    scaffold = topcode.Scaffold.from_heights(values, ['a', 'b', 'c'])
    assert scaffold.triangles.shape == (1, 3)
    assert not scaffold.interior.any()


def test_too_few_columns() -> None:
    """Tests that fewer than 3 columns raise an error."""
    with pytest.raises(ValueError, match = 'at least 3'):
        topcode.Scaffold.from_heights(_random_heights(2), ['a', 'b'])


def test_layout(grid: dict[str, tuple[float, float]]) -> None:
    """Tests that a layout given by the user is used.

    Args:
        grid: a layout on a square grid.

    """
    values = np.zeros((2, len(grid)))
    scaffold = topcode.Scaffold.from_heights(values, list(grid), layout = grid)
    assert np.allclose(scaffold.coordinates, np.array(list(grid.values())))
    assert scaffold.interior.sum() == 9
    with pytest.raises(ValueError, match = 'layout must give'):
        topcode.Scaffold.from_heights(
            values,
            list(grid),
            layout = np.zeros((3, 2)))


def test_lift() -> None:
    """Tests that lifting puts each vertex at its height."""
    values = _random_heights(4)
    scaffold = topcode.Scaffold.from_heights(values, ['a', 'b', 'c', 'd'])
    points = scaffold.lift(values[:2], relief = 2.0)
    assert points.shape == (2, 4, 3)
    assert np.allclose(points[:, :, 2], 2.0 * values[:2])
    assert np.allclose(points[0, :, :2], scaffold.coordinates)
