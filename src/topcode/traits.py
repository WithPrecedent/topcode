"""Encodes each row by the persistent homology of its surface.

A row's surface is a landscape over the scaffold: each column is a vertex
at the row's height for that column. Flooding the landscape from below
(the sublevel sets) shows its basins appear and merge, and the rings of low
ground that enclose a peak close and fill. Draining it from above (the
superlevel sets) does the same for its peaks. Persistent homology records
the height at which each basin or ring appears ("birth") and disappears
("death"). Long-lived features are the landscape's major structure, and
short-lived ones are noise. The features are computed with gudhi, on the
lower-star filtration of the row's triangles.

A missing value removes its vertex (and the edges and triangles that touch
it) from the row's surface, which can split the surface or leave holes in
it. These are measured by the Betti numbers and the Euler characteristic.

Contents:
    TopologicalTraitsEncoder: encodes each row by the persistent homology of
        its surface.

"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import gudhi
import numpy as np

from . import base

# The ways that each row's surface is filtered.
_DIRECTIONS: tuple[str, ...] = ('sublevel', 'superlevel')
# The statistics of the lifetimes of each dimension's features.
_STATISTICS: tuple[str, ...] = ('count', 'total', 'max', 'mean', 'entropy')


@dataclasses.dataclass(repr = False, eq = False, kw_only = True)
class TopologicalTraitsEncoder(base.ShapeEncoder):
    """Encodes each row by the persistent homology of its surface.

    For each direction ("sublevel" for basins and the rings around peaks,
    "superlevel" for peaks and the rings around basins) and each dimension
    (0 for connected pieces, 1 for rings), the features summarize the
    lifetimes (death minus birth) of the features that die:

    * `count`: how many there are.
    * `total`: the sum of their lifetimes (total persistence).
    * `max`: the longest lifetime.
    * `mean`: the mean lifetime.
    * `entropy`: the persistent entropy, `-sum(p * log(p))`, where `p` is
      each lifetime's share of the total. It is high when the lifetimes are
      even and low when one feature dominates.

    Then come the topology of the row's surface itself:

    * `betti_0`: number of separate pieces (more than 1 only when missing
      values split the surface).
    * `betti_1`: number of holes (left by missing values).
    * `euler`: the Euler characteristic, vertices - edges + triangles.

    And last, the Euler characteristic curve: `euler_curve_<i>` is the
    Euler characteristic of the part of the surface below the `i`th of
    `levels` heights. The heights are quantiles of the training heights, so
    the curve is on the same scale for every row.

    It also takes the parameters of `ShapeEncoder`.

    Args:
        levels: number of heights at which the Euler characteristic curve
            is measured. Defaults to 10.
        min_persistence: shortest lifetime of a feature that is counted.
            Defaults to 0.0, which counts every feature that lives at all.

    Attributes:
        thresholds_: the heights at which the Euler characteristic curve is
            measured.

    """

    label: ClassVar[str] = 'traits'

    levels: int = 10
    min_persistence: float = 0.0

    """ Private Methods """

    def _names(self) -> list[str]:
        """Returns the names of the features, without the prefix.

        Returns:
            Name of each feature, in the order of `_encode`'s columns.

        """
        names = [
            f'{direction}_h{dimension}_{statistic}'
            for direction in _DIRECTIONS
            for dimension in (0, 1)
            for statistic in _STATISTICS]
        names.extend(['betti_0', 'betti_1', 'euler'])
        names.extend(f'euler_curve_{index}' for index in range(self.levels))
        return names

    def _prepare(self, heights: np.ndarray) -> None:
        """Learns the heights at which the Euler characteristic curve is taken.

        Args:
            heights: training heights, with a column for each vertex.

        """
        values = self.relief * heights[~np.isnan(heights)]
        shares = np.linspace(0.0, 1.0, self.levels + 2)[1:-1]
        if values.size == 0:
            self.thresholds_ = np.zeros(self.levels)
        else:
            self.thresholds_ = np.quantile(values, shares)

    def _encode(self, heights: np.ndarray) -> np.ndarray:
        """Measures the persistent homology of each row's surface.

        Args:
            heights: heights with a row for each row of data and a column for
                each vertex. Missing values are `numpy.nan`.

        Returns:
            Array with a row for each row of `heights` and a column for each
                feature.

        """
        scaffold = self.scaffold_
        lifted = self.relief * heights
        present = ~np.isnan(lifted)
        edges = np.asarray(present[:, scaffold.edges].all(axis = 2))
        triangles = np.asarray(
            present[:, scaffold.triangles].all(axis = 2))
        euler = present.sum(axis = 1) - edges.sum(axis = 1)
        euler = euler + triangles.sum(axis = 1)
        curve = self._euler_curve(lifted)
        rows = []
        for row in range(len(lifted)):
            vertices = np.flatnonzero(present[row])
            row_edges = scaffold.edges[edges[row]]
            row_triangles = scaffold.triangles[triangles[row]]
            values = lifted[row]
            summary: list[float] = []
            betti = [0.0, 0.0]
            for sign in (1.0, -1.0):
                bars = _persistence(
                    sign * values,
                    vertices,
                    row_edges,
                    row_triangles,
                    self.min_persistence)
                for dimension in (0, 1):
                    intervals = bars[dimension]
                    finite = np.isfinite(intervals[:, 1])
                    lifetimes = intervals[finite, 1] - intervals[finite, 0]
                    summary.extend(_summarize(lifetimes))
                    if sign > 0:
                        betti[dimension] = float(np.sum(~finite))
            rows.append(summary + betti)
        topology = np.asarray(rows, dtype = float).reshape(len(lifted), -1)
        return np.column_stack([topology, euler, curve])

    def _euler_curve(self, lifted: np.ndarray) -> np.ndarray:
        """Returns the Euler characteristic of each row below each threshold.

        Args:
            lifted: lifted heights, with `numpy.nan` for missing values.

        Returns:
            Array with a row for each row and a column for each threshold.

        """
        scaffold = self.scaffold_
        filled = np.where(np.isnan(lifted), np.inf, lifted)
        edges = filled[:, scaffold.edges].max(axis = 2)
        triangles = filled[:, scaffold.triangles].max(axis = 2)
        thresholds = self.thresholds_
        vertices = (filled[:, :, None] <= thresholds).sum(axis = 1)
        joined = (edges[:, :, None] <= thresholds).sum(axis = 1)
        faces = (triangles[:, :, None] <= thresholds).sum(axis = 1)
        return np.asarray(vertices - joined + faces)


""" Private Functions """


def _persistence(
    values: np.ndarray,
    vertices: np.ndarray,
    edges: np.ndarray,
    triangles: np.ndarray,
    min_persistence: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns the persistence intervals of a lower-star filtration.

    Each simplex enters the filtration at the largest value of its vertices.

    Args:
        values: value of each vertex.
        vertices: the vertices in the complex.
        edges: the two vertices of each edge in the complex.
        triangles: the three vertices of each triangle in the complex.
        min_persistence: shortest lifetime of an interval that is kept.

    Returns:
        The intervals of dimension 0 and of dimension 1, each an array with
            a row for each interval and columns for its birth and death
            (`numpy.inf` for a feature that never dies).

    """
    empty = np.empty((0, 2))
    if vertices.size == 0:
        return empty, empty
    tree = gudhi.SimplexTree()
    tree.insert_batch(vertices[None, :], values[vertices])
    if len(edges):
        tree.insert_batch(edges.T, values[edges].max(axis = 1))
    if len(triangles):
        tree.insert_batch(triangles.T, values[triangles].max(axis = 1))
    tree.compute_persistence(min_persistence = min_persistence)
    intervals = []
    for dimension in (0, 1):
        found = np.asarray(
            tree.persistence_intervals_in_dimension(dimension),
            dtype = float)
        intervals.append(found.reshape(-1, 2))
    return intervals[0], intervals[1]


def _summarize(lifetimes: np.ndarray) -> list[float]:
    """Returns the count, total, max, mean, and entropy of some lifetimes.

    Args:
        lifetimes: the lifetimes of the features that die.

    Returns:
        The five statistics, all 0 when there are no lifetimes.

    """
    if lifetimes.size == 0:
        return [0.0] * len(_STATISTICS)
    total = float(lifetimes.sum())
    if total > 0:
        shares = lifetimes[lifetimes > 0] / total
        # Adding 0.0 turns a negative zero into a positive one.
        entropy = float(-np.sum(shares * np.log(shares))) + 0.0
    else:
        entropy = 0.0
    return [
        float(lifetimes.size),
        total,
        float(lifetimes.max()),
        total / lifetimes.size,
        entropy]
