"""Encodes each row by its heights in the vibrations of the scaffold.

This is one of the manifold decompositions in `topcode`: it splits a row's
surface into the vibrations of the scaffold, from smooth to rough, by
writing the row's heights in the basis of the eigenvectors of the
scaffold's Laplacian (a graph Fourier transform). The others are
`DimensionStrataEncoder` and `MorseSmaleEncoder`.

Contents:
    SpectralEncoder: encodes each row by its heights in the vibrations of
        the scaffold.

"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import numpy as np

from . import base

# Energies at most this small are treated as 0.
_TINY: float = 1e-12


@dataclasses.dataclass(repr = False, eq = False, kw_only = True)
class SpectralEncoder(base.ShapeEncoder):
    """Encodes each row by its heights in the vibrations of the scaffold.

    The eigenvectors of the scaffold's weighted graph Laplacian are its
    ways of vibrating, from the smoothest (the constant, with eigenvalue 0)
    to the roughest. Projecting a row's heights (less their training means)
    onto them is a graph Fourier transform: it splits the row's surface into
    smooth swells and fine ripples across related columns.

    The features are `coefficient_<i>` for the `n_components` smoothest
    vibrations, `energy` (the sum of the squared heights), `smoothness`
    (the Dirichlet energy, the sum over edges of weight times squared
    difference), `centroid` (the energy-weighted mean eigenvalue, high for
    a rough row), `entropy` (how evenly the energy is spread over
    the vibrations), and `band_<j>` (the share of energy in each of `bands`
    groups of vibrations, from smooth to rough).

    A missing value is replaced by the training mean of its column, which
    adds no energy. Each eigenvector's sign is set so that its largest
    entry is positive, which makes the features the same every time.

    It also takes the parameters of `ShapeEncoder`.

    Args:
        n_components: number of the smoothest vibrations whose coefficients
            are features. Defaults to 8.
        bands: number of groups of vibrations whose share of energy are
            features. Defaults to 3.

    Attributes:
        eigenvalues_: eigenvalues of the scaffold's Laplacian, smallest
            first.
        basis_: the matching eigenvectors, as columns.

    """

    label: ClassVar[str] = 'spectral'

    n_components: int = 8
    bands: int = 3

    """ Private Methods """

    def _names(self) -> list[str]:
        """Returns the names of the features, without the prefix.

        Returns:
            Name of each feature, in the order of `_encode`'s columns.

        """
        count = min(self.n_components, len(self.scaffold_.columns))
        names = [f'coefficient_{index}' for index in range(count)]
        names.extend(['energy', 'smoothness', 'centroid', 'entropy'])
        names.extend(f'band_{index}' for index in range(self._band_count()))
        return names

    def _prepare(self, heights: np.ndarray) -> None:  # noqa: ARG002
        """Finds the vibrations of the scaffold.

        Args:
            heights: training heights (unused, since the vibrations depend
                only on the scaffold).

        """
        values, vectors = np.linalg.eigh(self.scaffold_.laplacian)
        largest = np.argmax(np.abs(vectors), axis = 0)
        signs = np.sign(vectors[largest, np.arange(vectors.shape[1])])
        signs[signs == 0] = 1.0
        self.eigenvalues_ = np.clip(values, 0.0, None)
        self.basis_ = vectors * signs

    def _encode(self, heights: np.ndarray) -> np.ndarray:
        """Projects each row's heights onto the vibrations of the scaffold.

        Args:
            heights: heights with a row for each row of data and a column for
                each vertex. Missing values are `numpy.nan`.

        Returns:
            Array with a row for each row of `heights` and a column for each
                feature.

        """
        centered = heights - self.heights_.means_
        centered = self.relief * np.where(np.isnan(centered), 0.0, centered)
        coefficients = centered @ self.basis_
        power = coefficients ** 2
        energy = power.sum(axis = 1)
        smoothness = power @ self.eigenvalues_
        has = energy > _TINY
        safe = np.where(has, energy, 1.0)
        centroid = np.where(has, smoothness / safe, 0.0)
        shares = power / safe[:, None]
        logs = np.log(np.where(shares > 0, shares, 1.0))
        entropy = np.where(has, -np.sum(shares * logs, axis = 1), 0.0) + 0.0
        groups = np.array_split(np.arange(power.shape[1]), self._band_count())
        bands = np.column_stack([
            np.where(has, shares[:, group].sum(axis = 1), 0.0)
            for group in groups])
        count = min(self.n_components, power.shape[1])
        return np.column_stack([
            coefficients[:, :count], energy, smoothness, centroid, entropy,
            bands])

    def _band_count(self) -> int:
        """Returns the number of groups of vibrations.

        Returns:
            `bands`, limited to between 1 and the number of vertices.

        """
        return min(max(int(self.bands), 1), len(self.scaffold_.columns))
