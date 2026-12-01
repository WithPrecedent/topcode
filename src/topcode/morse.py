"""Encodes each row by the critical points and cells of its surface.

This is one of the manifold decompositions in `topcode`: it splits a row's
surface (each column a vertex, raised to the row's height for that column
over its place on the scaffold) into Morse-Smale cells, the vertices that
flow uphill to the same peak and downhill to the same pit. The others are
`DimensionStrataEncoder` and `SpectralEncoder`.

Contents:
    MorseSmaleEncoder: encodes each row by the critical points and
        Morse-Smale cells of its surface.

"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import numpy as np

from . import base

# Smallest distance between neighbors used for a slope.
_SHORTEST: float = 1e-12


@dataclasses.dataclass(repr = False, eq = False, kw_only = True)
class MorseSmaleEncoder(base.ShapeEncoder):
    """Encodes each row by the critical points and cells of its surface.

    On a row's surface, a vertex is a minimum (pit) if its neighbors are all
    higher, a maximum (peak) if they are all lower, and a saddle if, going
    around it, its neighbors switch between higher and lower 4 or more
    times (a saddle of multiplicity `switches / 2 - 1`). Only vertices whose
    neighbors surround them, with no values missing, can be saddles. Ties
    are broken by the order of the columns, so no two heights are equal.

    From each vertex, the steepest path uphill (by rise over distance on
    the scaffold) ends at a peak, and the steepest path downhill ends at a
    pit. The vertices that share a peak and a pit form a Morse-Smale cell.
    The cells split the surface into pieces on which the heights only rise
    from one pit to one peak.

    The features are `minima`, `maxima`, and `saddles` (counts of critical
    points), `critical_euler` (minima - saddles + maxima, which differs from
    the Euler characteristic by the critical points on the boundary of the
    surface), `cells` (the
    number of cells), `largest_cell` (the share of vertices in the largest),
    `cell_entropy` (how evenly the vertices are split among the cells), and
    `amplitude_mean` and `amplitude_max` (the rise from each vertex's pit to
    its peak).

    With `per_column`, three features for each vertex follow, which say
    where on the surface each column sits: `critical_<column>` (1 for a
    peak, -1 for a pit, and 0 otherwise), `saddle_<column>` (the vertex's
    multiplicity as a saddle, 0 if it is not one), and `amplitude_<column>`
    (the rise from the vertex's pit to its peak).

    A missing value removes its vertex. Statistics of no vertices are 0, as
    are the per-column features of a missing vertex.

    It also takes the parameters of `ShapeEncoder`.

    Args:
        per_column: whether to add the features of each vertex. Defaults to
            `False`.

    """

    label: ClassVar[str] = 'morse'

    per_column: bool = False

    """ Private Methods """

    def _names(self) -> list[str]:
        """Returns the names of the features, without the prefix.

        Returns:
            Name of each feature, in the order of `_encode`'s columns.

        """
        names = [
            'minima', 'maxima', 'saddles', 'critical_euler', 'cells',
            'largest_cell', 'cell_entropy', 'amplitude_mean',
            'amplitude_max']
        if self.per_column:
            for kind in ('critical', 'saddle', 'amplitude'):
                names.extend(
                    f'{kind}_{column}' for column in self.scaffold_.columns)
        return names

    def _encode(self, heights: np.ndarray) -> np.ndarray:
        """Finds the critical points and cells of each row's surface.

        Args:
            heights: heights with a row for each row of data and a column for
                each vertex. Missing values are `numpy.nan`.

        Returns:
            Array with a row for each row of `heights` and a column for each
                feature.

        """
        scaffold = self.scaffold_
        rows, size = heights.shape
        present = ~np.isnan(heights)
        lifted = np.where(present, self.relief * heights, 0.0)
        order = np.argsort(
            np.where(present, heights, np.inf),
            axis = 1,
            kind = 'stable')
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.arange(size)[None, :], axis = 1)
        real = scaffold.neighbors >= 0
        around = np.where(real, scaffold.neighbors, 0)
        # A missing vertex has no neighbors, so it never moves or counts.
        available = present[:, around] & real & present[:, :, None]
        higher = ranks[:, around] > ranks[:, :, None]
        has = available.any(axis = 2)
        minima = present & has & ~(available & ~higher).any(axis = 2)
        maxima = present & has & ~(available & higher).any(axis = 2)
        enclosed = (
            present & scaffold.interior[None, :]
            & (available | ~real).all(axis = 2))
        following = np.take_along_axis(
            higher,
            np.broadcast_to(scaffold.following, higher.shape),
            axis = 2)
        switches = ((higher != following) & real).sum(axis = 2)
        saddles = np.where(enclosed, np.maximum(switches // 2 - 1, 0), 0)
        up = self._climb(lifted, available, higher, around, 1.0)
        down = self._climb(lifted, available, ~higher, around, -1.0)
        index = np.arange(rows)[:, None]
        amplitude = np.where(present, lifted[index, up] - lifted[index, down],
                             0.0)
        cells, largest, entropy = _count_cells(up * size + down, present)
        count = np.maximum(present.sum(axis = 1), 1)
        minima_count = minima.sum(axis = 1)
        maxima_count = maxima.sum(axis = 1)
        saddle_count = saddles.sum(axis = 1)
        features = [
            minima_count, maxima_count, saddle_count,
            minima_count - saddle_count + maxima_count, cells, largest,
            entropy, amplitude.sum(axis = 1) / count,
            amplitude.max(axis = 1)]
        if self.per_column:
            critical = maxima.astype(float) - minima.astype(float)
            features.extend([critical, saddles, amplitude])
        return np.column_stack(features)

    def _climb(
        self,
        lifted: np.ndarray,
        available: np.ndarray,
        ahead: np.ndarray,
        around: np.ndarray,
        direction: float) -> np.ndarray:
        """Returns the vertex at the end of each vertex's steepest path.

        Args:
            lifted: lifted heights, with 0 for missing values.
            available: whether each neighbor of each vertex has a value.
            ahead: whether each neighbor is further along the path (higher,
                to climb; lower, to descend).
            around: the neighbors of each vertex (padding replaced by 0).
            direction: 1.0 to climb or -1.0 to descend.

        Returns:
            Array with a row for each row and the vertex that each vertex's
                path ends at (itself, for a peak or pit or missing vertex).

        """
        size = lifted.shape[1]
        rise = direction * (lifted[:, around] - lifted[:, :, None])
        # Columns placed at the same spot are 0 apart, so the distances are
        # kept above 0 to make a step to such a neighbor steep, not undefined.
        distances = np.maximum(self.scaffold_.distances, _SHORTEST)
        slope = np.where(available & ahead, rise / distances, -np.inf)
        best = np.argmax(slope, axis = 2)
        moves = np.isfinite(np.max(slope, axis = 2))
        step = np.take_along_axis(
            np.broadcast_to(around, slope.shape),
            best[..., None],
            axis = 2)[..., 0]
        pointer = np.where(moves, step, np.arange(size)[None, :])
        for _ in range(max(int(np.ceil(np.log2(size))) + 1, 1)):
            pointer = np.take_along_axis(pointer, pointer, axis = 1)
        return pointer


""" Private Functions """


def _count_cells(
    codes: np.ndarray,
    present: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Counts the Morse-Smale cells of each row and how the vertices split.

    Args:
        codes: the cell of each vertex, as `peak * vertices + pit`.
        present: whether each vertex has a value.

    Returns:
        The number of cells in each row, the share of its vertices in its
            largest cell, and the entropy of the shares.

    """
    rows, size = codes.shape
    row_of = np.broadcast_to(np.arange(rows)[:, None], codes.shape)
    keys = row_of[present].astype(np.int64) * (size * size) + codes[present]
    unique, counts = np.unique(keys, return_counts = True)
    owners = unique // (size * size)
    totals = np.maximum(present.sum(axis = 1), 1)
    shares = counts / totals[owners]
    cells = np.bincount(owners, minlength = rows).astype(float)
    entropy = np.bincount(
        owners,
        weights = -shares * np.log(shares),
        minlength = rows) + 0.0
    largest = np.zeros(rows)
    np.maximum.at(largest, owners, shares)
    return cells, largest, entropy
