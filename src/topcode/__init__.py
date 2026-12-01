"""Encodes each observation by the topology and geometry of its own shape.

`topcode` replaces the columns of each row with features of the shape that
the row makes. At `fit`, it learns how to turn each column into a height
(`ColumnHeights`) and where each column sits on a triangulated `Scaffold`
(columns that move together sit close). At `transform`, each row lifts the
scaffold into its own surface, each column raised to the row's height, and
an encoder measures that surface:

* `TopologicalTraitsEncoder`: persistent homology, Betti numbers, and the
  Euler characteristic curve.
* `GaussBonnetEncoder`: Gaussian and mean curvature, which add up to the
  surface's topology by the Gauss-Bonnet theorem.
* `DimensionStrataEncoder`: strata of the surface by local dimension.
* `MorseSmaleEncoder`: critical points and Morse-Smale cells.
* `SpectralEncoder`: the row's heights in the vibrations of the scaffold.
* `TopologyEncoder`: any of the above at once, on one shared scaffold.

Two more encoders build on these: `LayoutEnsembleEncoder` averages an
encoder's features over several layouts of the columns, and
`ShapeNeighborsEncoder` compares each row's shape with the shapes of the
nearest training rows.

Every encoder is a scikit-learn transformer that takes and returns
`pandas.DataFrame`s, accepts columns of any type, and can be used in a
`sklearn.pipeline.Pipeline` (or wrapped by `amos.Transformer`).

Contents:
    ColumnHeights: learns how to turn each column of a dataset into a height.
    Scaffold: the places of the columns and the triangles that join them.
    ShapeEncoder: base class for encoders that replace a row with features
        of its shape.
    TopologicalTraitsEncoder: encodes each row by the persistent homology of
        its surface.
    GaussBonnetEncoder: encodes each row by the curvature of its surface.
    DimensionStrataEncoder: encodes each row by the local dimension of its
        surface.
    MorseSmaleEncoder: encodes each row by the critical points and
        Morse-Smale cells of its surface.
    SpectralEncoder: encodes each row by its heights in the vibrations of
        the scaffold.
    TopologyEncoder: encodes each row by several topological methods at
        once.
    LayoutEnsembleEncoder: averages an encoder's features over several
        jittered layouts of the columns.
    ShapeNeighborsEncoder: adds how each row's shape compares with the
        nearest shapes of the training rows.

"""

from __future__ import annotations

from .base import ShapeEncoder
from .composite import TopologyEncoder
from .curvature import GaussBonnetEncoder
from .heights import ColumnHeights
from .morse import MorseSmaleEncoder
from .scaffolds import Scaffold
from .spectral import SpectralEncoder
from .strata import DimensionStrataEncoder
from .traits import TopologicalTraitsEncoder
from .wrappers import LayoutEnsembleEncoder, ShapeNeighborsEncoder

__version__ = '0.1.1'

__author__: str = 'Corey Rayburn Yung'

__all__: list[str] = [
    'ColumnHeights',
    'DimensionStrataEncoder',
    'GaussBonnetEncoder',
    'LayoutEnsembleEncoder',
    'MorseSmaleEncoder',
    'Scaffold',
    'ShapeEncoder',
    'ShapeNeighborsEncoder',
    'SpectralEncoder',
    'TopologicalTraitsEncoder',
    'TopologyEncoder']
