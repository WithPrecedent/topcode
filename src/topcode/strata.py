"""Encodes each row by the local dimension of its surface.

This is one of the manifold decompositions in `topcode`: it splits a row's
surface (each column a vertex, raised to the row's height for that column
over its place on the scaffold) into strata by local dimension, where the
surface is a needle (1), a sheet (2), or a rough volume (3). The others are
`MorseSmaleEncoder` and `SpectralEncoder`.

Contents:
    DimensionStrataEncoder: encodes each row by the local dimension of its
        surface.

"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import numpy as np
from scipy import spatial

from . import base

# Eigenvalues at most this small (relative to their sum) are treated as 0.
_TINY: float = 1e-12


@dataclasses.dataclass(repr = False, eq = False, kw_only = True)
class DimensionStrataEncoder(base.ShapeEncoder):
    """Encodes each row by the local dimension of its surface.

    Around each vertex, the lifted points of its `n_neighbors` nearest
    vertices on the scaffold (itself included) are analyzed by principal
    components. Their spread along each direction says how many dimensions
    the surface fills there:

    * 1 (a needle): the heights change so much more than the places that
      the points nearly lie on a line.
    * 2 (a sheet): the points nearly lie on a plane, tilted or not.
    * 3 (a volume): the heights are too rough for any plane.

    A vertex's stratum is the fewest directions that hold `variance` of the
    spread. Its continuous dimension is the participation ratio of the
    spread, `sum(spread) ** 2 / sum(spread ** 2)`, which runs from 1 to 3.

    The features are `dimension_mean` and `dimension_std` (of the
    participation ratio), `stratum_1`, `stratum_2`, and `stratum_3` (the
    share of vertices in each stratum), `stratum_entropy` (how evenly the
    vertices are split among the strata), `stratum_boundary` (the share of
    edges that join vertices of different strata), and `roughness_mean`
    and `roughness_max` (the share of the spread across the best plane).
    With `per_column`, a feature `dimension_<column>` for each vertex
    follows (0 where it is missing).

    A vertex that is missing, or has fewer than 3 neighbors with values,
    is left out. Statistics of no vertices are 0.

    It also takes the parameters of `ShapeEncoder`.

    Args:
        n_neighbors: number of vertices (itself included) around each
            vertex that are analyzed. Defaults to 7.
        variance: share of the spread that a stratum's directions must
            hold. Defaults to 0.9.
        per_column: whether to add the dimension at each vertex. Defaults
            to `False`.

    Attributes:
        neighborhoods_: the vertices analyzed around each vertex.

    """

    label: ClassVar[str] = 'strata'

    n_neighbors: int = 7
    variance: float = 0.9
    per_column: bool = False

    """ Private Methods """

    def _names(self) -> list[str]:
        """Returns the names of the features, without the prefix.

        Returns:
            Name of each feature, in the order of `_encode`'s columns.

        """
        names = [
            'dimension_mean', 'dimension_std', 'stratum_1', 'stratum_2',
            'stratum_3', 'stratum_entropy', 'stratum_boundary',
            'roughness_mean', 'roughness_max']
        if self.per_column:
            names.extend(
                f'dimension_{column}' for column in self.scaffold_.columns)
        return names

    def _prepare(self, heights: np.ndarray) -> None:  # noqa: ARG002
        """Finds the vertices nearest each vertex on the scaffold.

        Args:
            heights: training heights (unused, since the neighborhoods depend
                only on the scaffold).

        """
        coordinates = self.scaffold_.coordinates
        count = min(max(int(self.n_neighbors), 3), len(coordinates))
        tree = spatial.cKDTree(coordinates)
        _, nearest = tree.query(coordinates, k = count)
        self.neighborhoods_ = np.asarray(nearest, dtype = np.intp)

    def _encode(self, heights: np.ndarray) -> np.ndarray:
        """Measures the local dimension of each row's surface.

        Args:
            heights: heights with a row for each row of data and a column for
                each vertex. Missing values are `numpy.nan`.

        Returns:
            Array with a row for each row of `heights` and a column for each
                feature.

        """
        present = ~np.isnan(heights)
        points = self.scaffold_.lift(
            np.where(present, heights, 0.0),
            self.relief)
        nearby = points[:, self.neighborhoods_]
        weights = present[:, self.neighborhoods_].astype(float)
        counts = weights.sum(axis = 2)
        valid = present & (counts >= 3)  # noqa: PLR2004
        safe = np.maximum(counts, 1.0)[..., None]
        centers = np.einsum('rvk,rvkd->rvd', weights, nearby) / safe
        offsets = (nearby - centers[:, :, None]) * np.sqrt(weights)[..., None]
        spread = np.einsum('rvki,rvkj->rvij', offsets, offsets)
        spread = spread / safe[..., None]
        values = np.clip(np.linalg.eigvalsh(spread)[..., ::-1], 0.0, None)
        total = values.sum(axis = 2)
        flat = total <= _TINY
        valid = valid & ~flat
        total = np.where(valid, total, 1.0)
        squares = np.where(valid, (values ** 2).sum(axis = 2), 1.0)
        dimension = np.where(valid, total ** 2 / squares, 0.0)
        held = np.cumsum(values, axis = 2) / total[..., None]
        strata = 1 + (held < self.variance).sum(axis = 2)
        strata = np.where(valid, np.minimum(strata, 3), 0)
        roughness = np.where(valid, values[..., 2] / total, 0.0)
        count = valid.sum(axis = 1)
        safe_count = np.maximum(count, 1)
        mean = dimension.sum(axis = 1) / safe_count
        deviation = np.where(valid, (dimension - mean[:, None]) ** 2, 0.0)
        std = np.sqrt(deviation.sum(axis = 1) / safe_count)
        shares = np.column_stack([
            (strata == level).sum(axis = 1) / safe_count
            for level in (1, 2, 3)])
        logs = np.log(np.where(shares > 0, shares, 1.0))
        # Adding 0.0 turns a negative zero into a positive one.
        entropy = -np.sum(shares * logs, axis = 1) + 0.0
        edges = self.scaffold_.edges
        joined = valid[:, edges[:, 0]] & valid[:, edges[:, 1]]
        differ = joined & (strata[:, edges[:, 0]] != strata[:, edges[:, 1]])
        boundary = np.divide(
            differ.sum(axis = 1),
            joined.sum(axis = 1),
            out = np.zeros(len(heights)),
            where = joined.sum(axis = 1) > 0)
        columns = [
            mean, std, shares, entropy, boundary,
            roughness.sum(axis = 1) / safe_count, roughness.max(axis = 1)]
        if self.per_column:
            columns.append(dimension)
        return np.column_stack(columns)
