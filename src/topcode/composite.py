"""Encodes each row by several topological methods at once.

Contents:
    TopologyEncoder: encodes each row by several topological methods, which
        share one fitted scaffold.

"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np

from . import base, curvature, morse, spectral, strata, traits

# The encoder used for each name in `TopologyEncoder.methods`.
_METHODS: dict[str, type[base.ShapeEncoder]] = {
    'traits': traits.TopologicalTraitsEncoder,
    'gauss_bonnet': curvature.GaussBonnetEncoder,
    'strata': strata.DimensionStrataEncoder,
    'morse_smale': morse.MorseSmaleEncoder,
    'spectral': spectral.SpectralEncoder}


@dataclasses.dataclass(repr = False, eq = False, kw_only = True)
class TopologyEncoder(base.ShapeEncoder):
    """Encodes each row by several topological methods at once.

    The heights and the scaffold are learned once and shared by every
    method, so the methods describe the same surface. The features of each
    method are named with its encoder's label (such as "traits" or
    "curvature") unless `method_parameters` gives it another `prefix`.

    The methods are:

    * "traits": `TopologicalTraitsEncoder` (persistent homology).
    * "gauss_bonnet": `GaussBonnetEncoder` (curvature).
    * "strata": `DimensionStrataEncoder` (strata by local dimension).
    * "morse_smale": `MorseSmaleEncoder` (critical points and cells).
    * "spectral": `SpectralEncoder` (vibrations of the scaffold).

    ```py
    encoder = topcode.TopologyEncoder(
        methods = ('traits', 'gauss_bonnet'),
        method_parameters = {'gauss_bonnet': {'per_column': True}})
    ```

    It also takes the parameters of `ShapeEncoder`.

    Args:
        methods: names of the methods to use, in the order of their
            features. Defaults to every method.
        method_parameters: parameters for each method's encoder (those
            besides the parameters of `ShapeEncoder`), keyed by the
            method's name. Defaults to `None`.

    Attributes:
        encoders_: the fitted encoder of each method, keyed by its name.

    """

    label: ClassVar[str] = ''

    methods: Sequence[str] = tuple(_METHODS)
    method_parameters: Mapping[str, Mapping[str, Any]] | None = None

    """ Private Methods """

    def _names(self) -> list[str]:
        """Returns the names of every method's features, with their prefixes.

        Returns:
            Name of each feature, in the order of `_encode`'s columns.

        """
        return [
            name for encoder in self.encoders_.values()
            for name in encoder._feature_names()]

    def _prepare(self, heights: np.ndarray) -> None:
        """Builds and prepares the encoder of each method.

        Args:
            heights: training heights, with a column for each vertex.

        Raises:
            ValueError: if a name in `methods` or `method_parameters` is not
                a method.

        """
        parameters = dict(self.method_parameters or {})
        unknown = [name for name in [*self.methods, *parameters]
                   if name not in _METHODS]
        if unknown:
            raise ValueError(
                f'{unknown} are not methods. The methods are {list(_METHODS)}')
        self.encoders_ = {}
        for name in self.methods:
            encoder = _METHODS[name](
                relief = self.relief,
                **dict(parameters.get(name, {})))
            encoder.heights_ = self.heights_
            encoder.scaffold_ = self.scaffold_
            encoder._prepare(heights)
            self.encoders_[name] = encoder

    def _encode(self, heights: np.ndarray) -> np.ndarray:
        """Measures each row's surface with every method.

        Args:
            heights: heights with a row for each row of data and a column for
                each vertex. Missing values are `numpy.nan`.

        Returns:
            Array with a row for each row of `heights` and a column for each
                feature.

        """
        return np.column_stack([
            encoder._encode(heights) for encoder in self.encoders_.values()])
