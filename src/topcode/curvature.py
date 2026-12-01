"""Encodes each row by the curvature of its surface (the Gauss-Bonnet theorem).

A row's surface is a triangulated sheet: each column is a vertex, at the
row's height for that column, over its place on the scaffold. The discrete
Gauss-Bonnet theorem says that the curvature of such a sheet always adds up
to its topology:

    sum of Gaussian curvature inside + sum of turning on the boundary
        = 2 * pi * Euler characteristic

The Gaussian curvature at an inner vertex is its angle defect, `2 * pi`
minus the angles of the triangles that meet there. It is positive at a peak
or a pit, negative at a saddle, and 0 where the sheet is flat or only bent
one way. The turning at a boundary vertex is how far the boundary bends
there. A row with a large, uneven relief spends its fixed total of
curvature very differently from a flat row, so how the curvature is spread
out describes the shape. The mean curvature, from the angles between
neighboring triangles, measures how much the sheet bends.

Contents:
    GaussBonnetEncoder: encodes each row by the curvature of its surface.

"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import numpy as np
from scipy import sparse

from . import base

# Lengths and areas at most this small are treated as 0.
_TINY: float = 1e-12


@dataclasses.dataclass(repr = False, eq = False, kw_only = True)
class GaussBonnetEncoder(base.ShapeEncoder):
    """Encodes each row by the curvature of its surface.

    The features are:

    * `euler`: the Euler characteristic of the surface (vertices - edges +
      triangles), which the curvature always adds up to.
    * `total_curvature`: the sum of the angle defects at inner vertices.
    * `total_turning`: the sum of the turning at boundary vertices.
      `total_curvature + total_turning == 2 * pi * euler` for every row.
    * `positive_curvature` and `negative_curvature`: the sums of the
      positive (peaks and pits) and negative (saddles) angle defects.
    * `defect_mean`, `defect_std`, `defect_min`, and `defect_max`:
      statistics of the angle defects at inner vertices.
    * `density_mean` and `density_std`: statistics of the Gaussian
      curvature per unit of area (each angle defect divided by a third of
      the area of the triangles around its vertex).
    * `area_ratio`: the area of the surface divided by the area of the
      scaffold beneath it. It is 1 for a flat row and grows with the
      relief.
    * `mean_curvature`: the total mean curvature, half the sum over inner
      edges of length times the bend between the two triangles. Bends up
      (valleys) count as positive and bends down (ridges) as negative.
    * `absolute_mean_curvature`: the same sum with every bend counted as
      positive.

    With `per_column`, a feature `at_<column>` for each vertex follows: the
    angle defect there (or the turning, for a boundary vertex), or 0 if the
    vertex is not on the row's surface.

    A missing value removes its vertex and the triangles around it, so the
    surface can gain boundary and lose curvature. Statistics of no values
    are 0.

    It also takes the parameters of `ShapeEncoder`.

    Args:
        per_column: whether to add the curvature at each vertex. Defaults to
            `False`.

    """

    label: ClassVar[str] = 'curvature'

    per_column: bool = False

    """ Private Methods """

    def _names(self) -> list[str]:
        """Returns the names of the features, without the prefix.

        Returns:
            Name of each feature, in the order of `_encode`'s columns.

        """
        names = [
            'euler', 'total_curvature', 'total_turning',
            'positive_curvature', 'negative_curvature', 'defect_mean',
            'defect_std', 'defect_min', 'defect_max',
            'density_mean', 'density_std', 'area_ratio', 'mean_curvature',
            'absolute_mean_curvature']
        if self.per_column:
            names.extend(f'at_{column}' for column in self.scaffold_.columns)
        return names

    def _prepare(self, heights: np.ndarray) -> None:  # noqa: ARG002
        """Builds the incidence arrays that sum over triangles and edges.

        Args:
            heights: training heights (unused, since the arrays depend only
                on the scaffold).

        """
        scaffold = self.scaffold_
        size = len(scaffold.columns)
        count = len(scaffold.triangles)
        rows = np.arange(count)
        ones = np.ones(count)
        self.corners_ = [
            sparse.csr_matrix(
                (ones, (rows, scaffold.triangles[:, corner])),
                shape = (count, size))
            for corner in range(3)]
        self.touches_ = self.corners_[0] + self.corners_[1] + self.corners_[2]
        width = len(scaffold.edges)
        self.sides_ = sparse.csr_matrix(
            (np.ones(3 * count), (np.repeat(rows, 3),
                                  scaffold.triangle_edges.ravel())),
            shape = (count, width))
        self.ends_ = sparse.csr_matrix(
            (np.ones(2 * width), (np.repeat(np.arange(width), 2),
                                  scaffold.edges.ravel())),
            shape = (width, size))
        points = scaffold.coordinates[scaffold.triangles]
        first = points[:, 1] - points[:, 0]
        second = points[:, 2] - points[:, 0]
        self.planar_areas_ = 0.5 * np.abs(
            first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
        inner = np.flatnonzero(scaffold.edge_triangles[:, 1] >= 0)
        self.inner_ = inner
        # The vertex of the second triangle that is not on the shared edge.
        beyond = scaffold.triangles[scaffold.edge_triangles[inner, 1]]
        ends = scaffold.edges[inner]
        on_edge = (beyond == ends[:, [0]]) | (beyond == ends[:, [1]])
        self.beyond_ = beyond[~on_edge]

    def _encode(self, heights: np.ndarray) -> np.ndarray:
        """Measures the curvature of each row's surface.

        Args:
            heights: heights with a row for each row of data and a column for
                each vertex. Missing values are `numpy.nan`.

        Returns:
            Array with a row for each row of `heights` and a column for each
                feature.

        """
        scaffold = self.scaffold_
        present = ~np.isnan(heights)
        points = scaffold.lift(np.where(present, heights, 0.0), self.relief)
        kept = present[:, scaffold.triangles].all(axis = 2)
        corners = [points[:, scaffold.triangles[:, index]]
                   for index in range(3)]
        opposite = [
            np.linalg.norm(corners[(index + 2) % 3] - corners[(index + 1) % 3],
                           axis = 2)
            for index in range(3)]
        normals = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        areas = np.where(kept, 0.5 * np.linalg.norm(normals, axis = 2), 0.0)
        theta = np.zeros(heights.shape)
        for index in range(3):
            angle = _angle(
                opposite[(index + 1) % 3],
                opposite[(index + 2) % 3],
                opposite[index])
            angle = np.where(kept, angle, 0.0)
            theta += np.asarray(self.corners_[index].T @ angle.T).T
        floated = kept.astype(float)
        triangles = np.asarray(self.touches_.T @ floated.T).T
        surface = triangles > 0
        sides = np.asarray(self.sides_.T @ floated.T).T
        boundary = (sides == 1).astype(float)
        boundary_ends = np.asarray(self.ends_.T @ boundary.T).T
        contribution = 2 * np.pi - theta - np.pi * boundary_ends / 2
        contribution = np.where(surface, contribution, 0.0)
        inner = surface & (boundary_ends == 0)
        defects = np.where(inner, contribution, 0.0)
        turning = np.where(surface & ~inner, contribution, 0.0)
        euler = surface.sum(axis = 1) - (sides > 0).sum(axis = 1)
        euler = euler + kept.sum(axis = 1)
        shares = np.asarray(self.touches_.T @ areas.T).T / 3
        density = np.divide(
            defects,
            shares,
            out = np.zeros_like(defects),
            where = inner & (shares > _TINY))
        planar = kept.astype(float) @ self.planar_areas_
        ratio = np.divide(
            areas.sum(axis = 1),
            planar,
            out = np.zeros(len(heights)),
            where = planar > _TINY)
        bending, absolute = self._bend(points, normals, kept)
        columns = [
            euler, defects.sum(axis = 1), turning.sum(axis = 1),
            np.where(defects > 0, defects, 0.0).sum(axis = 1),
            np.where(defects < 0, defects, 0.0).sum(axis = 1),
            *_describe(defects, inner),
            *_describe(density, inner)[:2],
            ratio, bending, absolute]
        features = np.column_stack(columns)
        if self.per_column:
            features = np.column_stack([features, contribution])
        return features

    def _bend(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        kept: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns the total mean curvature of each row's surface.

        Args:
            points: lifted points, of shape (rows, vertices, 3).
            normals: normal of each triangle (upward, with a length of twice
                its area), of shape (rows, triangles, 3).
            kept: whether each triangle is on each row's surface.

        Returns:
            The signed and the absolute total mean curvature of each row.

        """
        scaffold = self.scaffold_
        rows = len(points)
        if self.inner_.size == 0:
            return np.zeros(rows), np.zeros(rows)
        first = scaffold.edge_triangles[self.inner_, 0]
        second = scaffold.edge_triangles[self.inner_, 1]
        start = scaffold.edges[self.inner_, 0]
        end = scaffold.edges[self.inner_, 1]
        both = kept[:, first] & kept[:, second]
        near, far = normals[:, first], normals[:, second]
        scale = np.linalg.norm(near, axis = 2) * np.linalg.norm(far, axis = 2)
        cosine = np.divide(
            np.sum(near * far, axis = 2),
            scale,
            out = np.ones(scale.shape),
            where = scale > _TINY)
        bend = np.arccos(np.clip(cosine, -1.0, 1.0))
        rise = np.sum(
            near * (points[:, self.beyond_] - points[:, start]),
            axis = 2)
        length = np.linalg.norm(points[:, end] - points[:, start], axis = 2)
        weighted = np.where(both, bend * length, 0.0)
        signed = 0.5 * np.sum(np.sign(rise) * weighted, axis = 1)
        return signed, 0.5 * np.sum(weighted, axis = 1)


""" Private Functions """


def _angle(
    first: np.ndarray,
    second: np.ndarray,
    opposite: np.ndarray) -> np.ndarray:
    """Returns the angle between two sides of triangles (law of cosines).

    Args:
        first: lengths of one side next to the angle.
        second: lengths of the other side next to the angle.
        opposite: lengths of the side opposite the angle.

    Returns:
        The angles in radians. A side of no length gives an angle of 0.

    """
    product = 2 * first * second
    cosine = np.divide(
        first ** 2 + second ** 2 - opposite ** 2,
        product,
        out = np.ones(product.shape),
        where = product > _TINY)
    return np.asarray(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _describe(
    values: np.ndarray,
    mask: np.ndarray) -> tuple[np.ndarray, ...]:
    """Returns the mean, standard deviation, min, and max of masked values.

    Args:
        values: values with a row for each row of data.
        mask: which values to include.

    Returns:
        The four statistics of each row, each 0 for a row with no values.

    """
    count = mask.sum(axis = 1)
    has = count > 0
    safe = np.maximum(count, 1)
    total = np.where(mask, values, 0.0).sum(axis = 1)
    mean = total / safe
    spread = np.where(mask, (values - mean[:, None]) ** 2, 0.0)
    std = np.sqrt(spread.sum(axis = 1) / safe)
    low = np.where(mask, values, np.inf).min(axis = 1)
    high = np.where(mask, values, -np.inf).max(axis = 1)
    return (
        np.where(has, mean, 0.0),
        np.where(has, std, 0.0),
        np.where(has, low, 0.0),
        np.where(has, high, 0.0))
