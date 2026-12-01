"""Where each column sits, and how the columns are joined into a surface.

A row of data is a list of values, which has no shape until each value has
a place. A `Scaffold` gives each column (vertex) a place in the plane and
joins the vertices into triangles. It is learned once, from the training
rows, so that it is the same for every row. Each row then lifts the
scaffold into its own surface by raising each vertex to the row's height for
that column.

By default, columns are placed by how strongly they are associated in the
training rows: the more two columns move together, the closer they sit.
The places come from classical multidimensional scaling of the distances
`1 - |association|`, and the triangles from a Delaunay triangulation of the
places. So the scaffold does not depend on the order of the columns. A
`layout` can be given instead when the columns already have places (such as
the cells of a grid or the times of a series).

With a `target` and a `target_weight` above 0, the distances also depend on
how much each column says about the target (its mutual information with
it): columns that say about as much sit closer, so the columns that matter
most for a prediction gather in one part of the surface.

The places are rescaled so that the median edge of the triangulation has a
length of 1. A height of 1 is then as large as the typical distance between
two neighboring columns.

Contents:
    Scaffold: the places of the columns and the triangles that join them.

"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from scipy import spatial
from sklearn import feature_selection
from sklearn.utils import multiclass

Correlation = Literal['pearson', 'kendall', 'spearman']

# The correlations that can measure the association between columns.
_CORRELATIONS: tuple[str, ...] = ('pearson', 'kendall', 'spearman')
# Smallest weight given to an edge of the scaffold, so that columns with no
# association to their neighbors stay joined to them.
_MINIMUM_WEIGHT: float = 1e-3
# Largest number of distinct numbers in a label that is read as classes.
_MAX_CLASSES: int = 20
# Fewest training rows with a target from which relevance is measured (one
# more than the neighbors used to estimate mutual information).
_MIN_RELEVANCE_ROWS: int = 4
# Times that the places are nudged when the triangulation leaves out a
# vertex (which happens when places coincide or are collinear).
_ATTEMPTS: int = 5


@dataclasses.dataclass
class Scaffold:
    """The places of the columns and the triangles that join them.

    Build a scaffold from training heights with `from_heights`, or directly
    from places and triangles. The arrays after `association` are derived
    from the others when the scaffold is created.

    Args:
        columns: names of the vertices.
        coordinates: place of each vertex in the plane, with a row for each
            vertex. They are rescaled so that the median edge has a length
            of 1.
        triangles: the three vertices of each triangle, with a row for each
            triangle. They are reordered to run counterclockwise.
        association: strength of the association (from 0 to 1) between each
            pair of vertices. Defaults to `None`, which uses 1 for every
            pair.

    Attributes:
        edges: the two vertices of each edge, smaller first.
        triangle_edges: the edge opposite each vertex of each triangle.
        edge_triangles: the one or two triangles beside each edge, with -1
            in the second column for an edge on the boundary.
        lengths: length of each edge in the plane.
        weights: strength of the association across each edge, at least
            0.001.
        neighbors: the neighbors of each vertex, in counterclockwise order
            around it, padded with -1.
        distances: the distance to each neighbor in the plane, padded with
            `numpy.inf`.
        following: the position in `neighbors` of the next neighbor around
            each vertex (the first follows the last). Padding points to
            itself.
        interior: whether each vertex is surrounded by triangles (and so
            not on the boundary).

    """

    columns: list[str]
    coordinates: np.ndarray
    triangles: np.ndarray
    association: np.ndarray | None = None
    edges: np.ndarray = dataclasses.field(init = False, repr = False)
    triangle_edges: np.ndarray = dataclasses.field(init = False, repr = False)
    edge_triangles: np.ndarray = dataclasses.field(init = False, repr = False)
    lengths: np.ndarray = dataclasses.field(init = False, repr = False)
    weights: np.ndarray = dataclasses.field(init = False, repr = False)
    neighbors: np.ndarray = dataclasses.field(init = False, repr = False)
    distances: np.ndarray = dataclasses.field(init = False, repr = False)
    following: np.ndarray = dataclasses.field(init = False, repr = False)
    interior: np.ndarray = dataclasses.field(init = False, repr = False)

    """ Initialization Methods """

    def __post_init__(self) -> None:
        """Derives the edges, neighbors, and weights of the scaffold.

        Raises:
            ValueError: if there are fewer than 3 vertices or the arrays do
                not match the number of vertices.

        """
        size = len(self.columns)
        if size < 3:  # noqa: PLR2004
            raise ValueError(
                f'A scaffold needs at least 3 columns, but there are {size}')
        self.coordinates = np.asarray(self.coordinates, dtype = float)
        if self.coordinates.shape != (size, 2):
            raise ValueError(
                f'coordinates must have the shape ({size}, 2), not '
                f'{self.coordinates.shape}')
        if self.association is None:
            self.association = np.ones((size, size))
        self.association = np.asarray(self.association, dtype = float)
        self.triangles = _orient(
            np.asarray(self.triangles, dtype = np.intp),
            self.coordinates)
        self.edges, self.triangle_edges = _find_edges(self.triangles)
        self.edge_triangles = _find_edge_triangles(
            self.triangle_edges,
            len(self.edges))
        lengths = _measure(self.coordinates, self.edges)
        median = np.median(lengths)
        if median > 0:
            self.coordinates = self.coordinates / median
        self.lengths = _measure(self.coordinates, self.edges)
        self.weights = np.maximum(
            self.association[self.edges[:, 0], self.edges[:, 1]],
            _MINIMUM_WEIGHT)
        self.neighbors, self.distances, self.following = _surround(
            self.coordinates,
            self.edges)
        boundary = self.edges[self.edge_triangles[:, 1] < 0]
        self.interior = np.ones(size, dtype = bool)
        self.interior[boundary.ravel()] = False

    """ Class Methods """

    @classmethod
    def from_heights(
        cls,
        heights: np.ndarray,
        columns: Sequence[str],
        association: str | np.ndarray = 'spearman',
        layout: Any = None,
        *,
        target: Any = None,
        target_weight: float = 0.0) -> Scaffold:
        """Learns a scaffold from the heights of the training rows.

        Args:
            heights: training heights, with a column for each vertex.
            columns: names of the vertices.
            association: how to measure the association between columns:
                "spearman", "pearson", or "kendall" (correlations, of which
                the absolute value is used), or a square array of
                strengths from 0 to 1. Defaults to "spearman".
            layout: places of the vertices to use instead of learning them:
                an array with a row for each vertex and 2 columns, a
                mapping from each name in `columns` to a pair, or a
                `pandas.DataFrame` indexed by the names. Defaults to `None`,
                which learns the places from the association.
            target: the label of each training row (classes, or numbers for
                a regression), used when `target_weight` is above 0.
                Defaults to `None`.
            target_weight: how much the places depend on how much each
                column says about `target`, from 0 (not at all) to 1 (only
                on that). Defaults to 0.0.

        Returns:
            The scaffold.

        Raises:
            ValueError: if there are fewer than 3 columns, `target_weight`
                is not from 0 to 1, or it is above 0 and `target` is
                missing or has a different number of rows than `heights`.

        """
        size = len(columns)
        if size < 3:  # noqa: PLR2004
            raise ValueError(
                f'A scaffold needs at least 3 columns, but there are {size}')
        if not 0.0 <= target_weight <= 1.0:
            raise ValueError(
                f'target_weight must be from 0 to 1, not {target_weight}')
        strength = _associate(heights, association, size)
        if layout is None:
            distance = 1.0 - strength
            if target_weight > 0:
                relevance = _relevance(heights, target)
                gap = np.abs(relevance[:, None] - relevance[None, :])
                distance = (
                    (1.0 - target_weight) * distance + target_weight * gap)
            coordinates = _embed(distance)
        else:
            coordinates = _read_layout(layout, columns)
        triangles = _triangulate(coordinates)
        return cls(
            columns = list(columns),
            coordinates = coordinates,
            triangles = triangles,
            association = strength)

    """ Properties """

    @property
    def laplacian(self) -> np.ndarray:
        """Returns the weighted graph Laplacian of the edges.

        Returns:
            Square array `D - W`, where `W` holds the weight of each edge
                and `D` is the diagonal array of the sums of the weights at
                each vertex.

        """
        size = len(self.columns)
        adjacency = np.zeros((size, size))
        first, second = self.edges[:, 0], self.edges[:, 1]
        adjacency[first, second] = self.weights
        adjacency[second, first] = self.weights
        return np.diag(adjacency.sum(axis = 1)) - adjacency

    """ Public Methods """

    def lift(self, heights: np.ndarray, relief: float = 1.0) -> np.ndarray:
        """Returns the points of each row's surface in three dimensions.

        Args:
            heights: heights with a row for each row of data and a column
                for each vertex.
            relief: what the heights are multiplied by. Defaults to 1.0.

        Returns:
            Array of shape (rows, vertices, 3): the place of each vertex in
                the plane, then its height times `relief`.

        """
        points = np.empty((*heights.shape, 3))
        points[:, :, :2] = self.coordinates
        points[:, :, 2] = relief * heights
        return points


""" Private Functions """


def _associate(
    heights: np.ndarray,
    association: str | np.ndarray,
    size: int) -> np.ndarray:
    """Returns the strength of the association between each pair of columns.

    Args:
        heights: training heights, with a column for each vertex.
        association: the name of a correlation or a square array of
            strengths.
        size: number of vertices.

    Returns:
        Symmetric square array of strengths from 0 to 1, with 1 on the
            diagonal. A pair that cannot be measured (such as a column that
            never varies) has a strength of 0.

    Raises:
        ValueError: if `association` is an unknown name or an array of the
            wrong shape.

    """
    if isinstance(association, str):
        if association not in _CORRELATIONS:
            raise ValueError(
                f'association must be one of {_CORRELATIONS} or an array, '
                f'not {association!r}')
        frame = pd.DataFrame(heights)
        method = cast('Correlation', association)
        matrix = frame.corr(method = method, min_periods = 2).to_numpy()
    else:
        matrix = np.asarray(association, dtype = float)
        if matrix.shape != (size, size):
            raise ValueError(
                f'association must have the shape ({size}, {size}), not '
                f'{matrix.shape}')
    strength = np.clip(np.abs(np.nan_to_num(matrix, nan = 0.0)), 0.0, 1.0)
    strength = (strength + strength.T) / 2
    np.fill_diagonal(strength, 1.0)
    return np.asarray(strength)


def _relevance(heights: np.ndarray, target: Any) -> np.ndarray:
    """Returns how much each column says about the target, from 0 to 1.

    It is each column's mutual information with the target, divided by the
    largest. Missing heights are filled with their column's mean, and rows
    without a target are left out. With fewer than 4 rows, the relevance
    cannot be measured and is 0 for every column.

    Args:
        heights: training heights, with a column for each vertex.
        target: the label of each training row.

    Returns:
        The relevance of each column, 1 for the most relevant (or 0 for
            every column, if none says anything).

    Raises:
        ValueError: if `target` is missing, is not one column, or has a
            different number of rows than `heights`.

    """
    if target is None:
        raise ValueError('target_weight above 0 needs a target (y in fit)')
    labels = np.asarray(target)
    if labels.ndim == 2 and labels.shape[1] == 1:  # noqa: PLR2004
        labels = labels[:, 0]
    if labels.ndim != 1 or len(labels) != len(heights):
        raise ValueError(
            'The target must be one column with a value for each of the '
            f'{len(heights)} training rows')
    known = pd.notna(labels)
    values = heights[known]
    labels = labels[known]
    if len(labels) < _MIN_RELEVANCE_ROWS:
        return np.zeros(heights.shape[1])
    means = np.nan_to_num(np.nanmean(values, axis = 0), nan = 0.0)
    values = np.where(np.isnan(values), means, values)
    if _guess_task(labels) == 'regression':
        information = feature_selection.mutual_info_regression(
            values,
            labels.astype(float),
            random_state = 0)
    else:
        information = feature_selection.mutual_info_classif(
            values,
            labels,
            random_state = 0)
    largest = information.max(initial = 0.0)
    if largest <= 0:
        return np.zeros(heights.shape[1])
    return np.asarray(information / largest)


def _guess_task(labels: np.ndarray) -> str:
    """Returns whether a label is for a classification or a regression.

    A label is numbers to regress on if it is numeric (not boolean) and
    either has fractions or has more than 20 distinct values. Otherwise it
    is classes.

    Args:
        labels: the label of each row, with no missing values.

    Returns:
        "classification" or "regression".

    """
    if labels.dtype.kind not in 'iuf':
        return 'classification'
    if multiclass.type_of_target(labels) == 'continuous':
        return 'regression'
    if len(np.unique(labels)) > _MAX_CLASSES:
        return 'regression'
    return 'classification'


def _embed(distance: np.ndarray) -> np.ndarray:
    """Places the vertices in the plane by classical multidimensional scaling.

    Args:
        distance: symmetric square array of distances between vertices.

    Returns:
        Array with a row for each vertex and 2 columns. Each axis is turned
            so that its largest value (in size) is positive, which makes
            the places the same every time. If the distances do not spread
            the vertices out, they are placed around a circle.

    """
    size = len(distance)
    centering = np.eye(size) - 1.0 / size
    gram = -0.5 * centering @ (distance ** 2) @ centering
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1][:2]
    scales = np.sqrt(np.clip(values[order], 0.0, None))
    coordinates = vectors[:, order] * scales
    if not np.any(scales > 1e-12):  # noqa: PLR2004
        angles = 2 * np.pi * np.arange(size) / size
        return np.column_stack([np.cos(angles), np.sin(angles)])
    largest = np.argmax(np.abs(coordinates), axis = 0)
    signs = np.sign(coordinates[largest, [0, 1]])
    signs[signs == 0] = 1.0
    return np.asarray(coordinates * signs)


def _read_layout(layout: Any, columns: Sequence[str]) -> np.ndarray:
    """Returns the places of the vertices from a layout given by the user.

    Args:
        layout: an array, a mapping from names to pairs, or a
            `pandas.DataFrame` indexed by names.
        columns: names of the vertices.

    Returns:
        Array with a row for each vertex and 2 columns.

    Raises:
        ValueError: if the layout does not have 2 numbers for each vertex.

    """
    if isinstance(layout, pd.DataFrame):
        coordinates = layout.loc[list(columns)].to_numpy(dtype = float)
    elif isinstance(layout, Mapping):
        coordinates = np.array(
            [layout[column] for column in columns],
            dtype = float)
    else:
        coordinates = np.asarray(layout, dtype = float)
    if coordinates.shape != (len(columns), 2):
        raise ValueError(
            f'layout must give 2 numbers for each of the {len(columns)} '
            f'columns, but it has the shape {coordinates.shape}')
    return coordinates


def _triangulate(coordinates: np.ndarray) -> np.ndarray:
    """Returns a Delaunay triangulation that uses every vertex.

    Places that coincide or lie on a line can leave a vertex out of the
    triangulation. They are then nudged by a tiny, repeatable amount.

    Args:
        coordinates: place of each vertex in the plane.

    Returns:
        The three vertices of each triangle.

    Raises:
        ValueError: if no triangulation uses every vertex.

    """
    size = len(coordinates)
    if size == 3:  # noqa: PLR2004
        return np.array([[0, 1, 2]], dtype = np.intp)
    spread = float(np.ptp(coordinates)) or 1.0
    generator = np.random.default_rng(0)
    points = coordinates
    triangles: np.ndarray
    for _ in range(_ATTEMPTS):
        try:
            triangulation = spatial.Delaunay(points, qhull_options = 'QJ')
        except spatial.QhullError:
            triangles = np.empty((0, 3), dtype = np.intp)
        else:
            triangles = triangulation.simplices
        if np.unique(triangles).size == size:
            return _drop_slivers(triangles, coordinates)
        points = coordinates + generator.normal(
            scale = 1e-6 * spread,
            size = coordinates.shape)
    raise ValueError('The columns could not be joined into triangles')


def _drop_slivers(
    triangles: np.ndarray,
    coordinates: np.ndarray) -> np.ndarray:
    """Removes triangles whose corners lie on a line.

    Nudging places that lie on a line (such as the sides of a grid) lets the
    triangulation join them with triangles of no area. These are removed,
    unless that would leave a vertex out of every triangle (as when all of
    the places lie on one line).

    Args:
        triangles: the three vertices of each triangle.
        coordinates: place of each vertex in the plane.

    Returns:
        The triangles that have an area.

    """
    first = coordinates[triangles[:, 1]] - coordinates[triangles[:, 0]]
    second = coordinates[triangles[:, 2]] - coordinates[triangles[:, 0]]
    area = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    spread = float(np.ptp(coordinates)) or 1.0
    kept = triangles[area > 1e-9 * spread ** 2]
    if np.unique(kept).size == len(coordinates):
        return np.asarray(kept)
    return triangles


def _orient(triangles: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    """Reorders the vertices of each triangle to run counterclockwise.

    Args:
        triangles: the three vertices of each triangle.
        coordinates: place of each vertex in the plane.

    Returns:
        The triangles, counterclockwise in the plane.

    """
    first = coordinates[triangles[:, 1]] - coordinates[triangles[:, 0]]
    second = coordinates[triangles[:, 2]] - coordinates[triangles[:, 0]]
    signed = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    oriented = triangles.copy()
    clockwise = signed < 0
    oriented[clockwise, 1] = triangles[clockwise, 2]
    oriented[clockwise, 2] = triangles[clockwise, 1]
    return oriented


def _find_edges(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the edges of the triangles.

    Args:
        triangles: the three vertices of each triangle.

    Returns:
        The two vertices of each edge (smaller first), and the edge opposite
            each vertex of each triangle.

    """
    pairs = np.concatenate([
        triangles[:, [1, 2]],
        triangles[:, [2, 0]],
        triangles[:, [0, 1]]])
    pairs.sort(axis = 1)
    edges, inverse = np.unique(pairs, axis = 0, return_inverse = True)
    opposite = inverse.reshape(3, len(triangles)).T
    return edges, opposite


def _find_edge_triangles(
    triangle_edges: np.ndarray,
    count: int) -> np.ndarray:
    """Returns the triangles beside each edge.

    Args:
        triangle_edges: the edge opposite each vertex of each triangle.
        count: number of edges.

    Returns:
        Array with a row for each edge and 2 columns: the triangles beside
            it, with -1 in the second column for an edge on the boundary.

    """
    beside = np.full((count, 2), -1, dtype = np.intp)
    for triangle, edges in enumerate(triangle_edges):
        for edge in edges:
            slot = 0 if beside[edge, 0] < 0 else 1
            beside[edge, slot] = triangle
    return beside


def _measure(coordinates: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Returns the length of each edge in the plane.

    Args:
        coordinates: place of each vertex in the plane.
        edges: the two vertices of each edge.

    Returns:
        Length of each edge.

    """
    differences = coordinates[edges[:, 1]] - coordinates[edges[:, 0]]
    return np.asarray(np.linalg.norm(differences, axis = 1))


def _surround(
    coordinates: np.ndarray,
    edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns the neighbors of each vertex in counterclockwise order.

    In a triangulation of the plane, the neighbors of a vertex in order of
    their angle around it form its link: a loop for a vertex inside the
    triangulation and a path for a vertex on its boundary.

    Args:
        coordinates: place of each vertex in the plane.
        edges: the two vertices of each edge.

    Returns:
        The neighbors of each vertex (padded with -1), the distance to each
            (padded with `numpy.inf`), and the position of the next
            neighbor around each vertex (padding points to itself).

    """
    size = len(coordinates)
    rings: list[list[int]] = [[] for _ in range(size)]
    for first, second in edges:
        rings[first].append(int(second))
        rings[second].append(int(first))
    width = max(len(ring) for ring in rings)
    neighbors = np.full((size, width), -1, dtype = np.intp)
    distances = np.full((size, width), np.inf)
    following = np.tile(np.arange(width), (size, 1))
    for vertex, ring in enumerate(rings):
        others = np.array(ring, dtype = np.intp)
        offsets = coordinates[others] - coordinates[vertex]
        others = others[np.argsort(np.arctan2(offsets[:, 1], offsets[:, 0]))]
        degree = len(others)
        neighbors[vertex, :degree] = others
        distances[vertex, :degree] = np.linalg.norm(
            coordinates[others] - coordinates[vertex],
            axis = 1)
        following[vertex, :degree] = (np.arange(degree) + 1) % degree
    return neighbors, distances, following
