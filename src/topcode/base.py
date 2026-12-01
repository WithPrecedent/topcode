"""Base class for encoders that replace a row with features of its shape.

Every encoder in `topcode` works the same way, as the encoders of
category_encoders do:

1. `fit` learns how to turn each chosen column into a height (see
   `ColumnHeights`) and learns a `Scaffold` that places and joins the
   columns, both from the training rows.
2. `transform` lifts the scaffold into a surface for each row (each vertex
   raised to the row's height for its column) and measures that surface.
   The measurements replace the chosen columns. The other columns are kept
   as they are.

Because each row's features come only from that row's own values, rows can
be encoded in any number of pieces and at once (`n_jobs`).

Contents:
    ShapeEncoder: base class for encoders that replace a row with features
        of its shape.

"""

from __future__ import annotations

import abc
import dataclasses
from collections.abc import Sequence
from typing import Any, ClassVar, Self

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from . import heights, scaffolds


@dataclasses.dataclass(repr = False, eq = False, kw_only = True)
# scikit-learn has no type hints, so its classes are `Any` to mypy.
class ShapeEncoder(
    TransformerMixin,  # type: ignore[no-any-unimported]
    BaseEstimator,  # type: ignore[no-any-unimported]
    abc.ABC):
    """Base class for encoders that replace a row with features of its shape.

    A subclass names its features in `_names` and measures them in
    `_encode`. It can learn more from the training heights in `_prepare`.

    Args:
        cols: names of the columns that make each row's shape. Defaults to
            `None`, which uses every column.
        association: how to measure the association between columns, which
            places them on the scaffold: "spearman", "pearson", or "kendall"
            (correlations, of which the absolute value is used), or a square
            array of strengths from 0 to 1. Defaults to "spearman".
        layout: places of the columns to use instead of learning them (see
            `Scaffold.from_heights`). Defaults to `None`.
        target_weight: how much the places of the columns depend on how
            much each says about the label `y` given to `fit` (see
            `Scaffold.from_heights`), from 0 (not at all) to 1 (only on
            that). Defaults to 0.0.
        scale: how to rescale the columns into heights: "standard",
            "robust", "minmax", "rank", or "none" (see `ColumnHeights`).
            Defaults to "standard".
        relief: what the heights are multiplied by when a row is lifted.
            The places of the columns are scaled so that neighboring columns
            are about 1 apart, so `relief` sets how steep the surfaces are.
            Defaults to 1.0.
        pre_encoder: a transformer that turns the columns that are not
            boolean, numeric, or times into numbers, such as an encoder from
            category_encoders. Defaults to `None`, which uses the share of
            the training rows with each value.
        keep_original: whether to keep the columns in `cols` in the output.
            Defaults to `False`, which replaces them with the features.
        return_df: whether `transform` returns a `pandas.DataFrame` (instead
            of a `numpy.ndarray`). Defaults to `True`.
        prefix: what the name of each feature starts with. Defaults to
            `None`, which uses the encoder's `label`.
        max_mode_share: largest share of the training rows that a feature's
            most common value can have for the feature to be kept. Features
            above it hardly vary (such as counts of critical points on a
            surface of few columns) and are dropped at `fit`. Defaults to
            `None`, which keeps every feature.
        n_jobs: number of rows' pieces to encode at once, as in joblib.
            Defaults to `None`, which encodes them one after another.
        chunk_size: number of rows in each piece. Defaults to 2048.

    Attributes:
        n_features_in_: number of columns seen by `fit`.
        feature_names_in_: names of the columns seen by `fit`, when they
            were given as a `pandas.DataFrame`.
        cols_: names of the columns that make each row's shape.
        heights_: the fitted `ColumnHeights`.
        scaffold_: the fitted `Scaffold`.
        passthrough_: names of the columns kept in the output.
        kept_: whether each feature is kept (when `max_mode_share` is set),
            or `None` when every feature is kept.

    """

    # Default start of the name of each feature.
    label: ClassVar[str] = 'shape'

    cols: Sequence[Any] | None = None
    association: str | np.ndarray = 'spearman'
    layout: Any = None
    target_weight: float = 0.0
    scale: heights.Scale = 'standard'
    relief: float = 1.0
    pre_encoder: Any = None
    keep_original: bool = False
    return_df: bool = True
    prefix: str | None = None
    max_mode_share: float | None = None
    n_jobs: int | None = None
    chunk_size: int = 2048

    """ Required Methods """

    @abc.abstractmethod
    def _names(self) -> list[str]:
        """Returns the names of the features, without the prefix.

        Returns:
            Name of each feature, in the order of `_encode`'s columns.

        """

    @abc.abstractmethod
    def _encode(self, heights: np.ndarray) -> np.ndarray:
        """Measures the shape of each row.

        Args:
            heights: heights with a row for each row of data and a column for
                each vertex of `scaffold_`. Missing values are `numpy.nan`.

        Returns:
            Array with a row for each row of `heights` and a column for each
                feature.

        """

    """ Public Methods """

    def fit(self, X: Any, y: Any = None) -> Self:  # noqa: N803
        """Learns the heights and the scaffold from the training rows.

        Args:
            X: the training rows, as a `pandas.DataFrame` or an array.
            y: the label of each training row, which is given to
                `pre_encoder` and, if `target_weight` is above 0, used to
                place the columns. Defaults to `None`.

        Returns:
            The fitted encoder.

        Raises:
            ValueError: if a name in `cols` is not a column of `X`, the
                columns make fewer than 3 vertices, `target_weight` is
                above 0 without `y`, or `max_mode_share` is not above 0 and
                at most 1.

        """
        frame = self._to_frame(X, fitting = True)
        if self.cols is None:
            self.cols_ = list(frame.columns)
        else:
            self.cols_ = list(self.cols)
            missing = [column for column in self.cols_
                       if column not in frame.columns]
            if missing:
                raise ValueError(f'The columns {missing} are not in X')
        self.heights_ = heights.ColumnHeights(
            scale = self.scale,
            pre_encoder = self.pre_encoder)
        lifted = self.heights_.fit_transform(frame[self.cols_], y)
        if lifted.shape[1] < 3:  # noqa: PLR2004
            raise ValueError(
                'A shape needs at least 3 columns, but X has '
                f'{lifted.shape[1]} feature(s) to make it from')
        self.scaffold_ = scaffolds.Scaffold.from_heights(
            lifted,
            columns = self.heights_.columns_,
            association = self.association,
            layout = self.layout,
            target = y,
            target_weight = self.target_weight)
        self.passthrough_ = [
            column for column in frame.columns
            if self.keep_original or column not in self.cols_]
        self._prepare(lifted)
        self.kept_ = None
        if self.max_mode_share is not None:
            if not 0.0 < self.max_mode_share <= 1.0:
                raise ValueError(
                    'max_mode_share must be above 0 and at most 1, not '
                    f'{self.max_mode_share}')
            shares = _mode_shares(self._run(lifted))
            self.kept_ = shares <= self.max_mode_share
        return self

    def transform(self, X: Any) -> pd.DataFrame | np.ndarray:  # noqa: N803
        """Replaces the chosen columns of each row with its shape's features.

        Args:
            X: rows with the columns seen by `fit`.

        Returns:
            The columns in `passthrough_` and then the features, as a
                `pandas.DataFrame` with the index of `X` or, if `return_df`
                is `False`, as an array.

        """
        check_is_fitted(self, 'scaffold_')
        frame = self._to_frame(X)
        lifted = self.heights_.transform(frame[self.cols_])
        measured = self._run(lifted)
        if getattr(self, 'kept_', None) is not None:
            measured = measured[:, self.kept_]
        features = pd.DataFrame(
            measured,
            index = frame.index,
            columns = self._feature_names())
        output = pd.concat([frame[self.passthrough_], features], axis = 1)
        output.columns = self.get_feature_names_out()
        return output if self.return_df else output.to_numpy()

    def get_feature_names_out(
        self,
        input_features: Any = None) -> np.ndarray:  # noqa: ARG002
        """Returns the names of the columns made by `transform`.

        Args:
            input_features: ignored. It is accepted for compatibility with
                scikit-learn. Defaults to `None`.

        Returns:
            The names of the kept columns and then of the features.

        """
        check_is_fitted(self, 'scaffold_')
        names = [str(column) for column in self.passthrough_]
        return np.asarray(names + self._feature_names(), dtype = object)

    """ Private Methods """

    def _prepare(self, heights: np.ndarray) -> None:
        """Learns what the encoder needs beyond the heights and scaffold.

        Subclasses that need more from the training rows override this.

        Args:
            heights: training heights, with a column for each vertex.

        """

    def _feature_names(self) -> list[str]:
        """Returns the names of the features, with the prefix.

        Returns:
            Name of each feature that is kept.

        """
        prefix = self.label if self.prefix is None else self.prefix
        names = self._names()
        if prefix:
            names = [f'{prefix}_{name}' for name in names]
        kept = getattr(self, 'kept_', None)
        if kept is None:
            return names
        return [name for name, keep in zip(names, kept, strict = True)
                if keep]

    def _run(self, heights: np.ndarray) -> np.ndarray:
        """Encodes the rows in pieces of `chunk_size`, at once if asked.

        Args:
            heights: heights with a column for each vertex.

        Returns:
            Array with a row for each row of `heights` and a column for each
                feature.

        """
        if len(heights) == 0:
            return np.empty((0, len(self._names())))
        size = max(int(self.chunk_size), 1)
        pieces = [
            heights[start:start + size]
            for start in range(0, len(heights), size)]
        if self.n_jobs in (None, 1) or len(pieces) == 1:
            results = [self._encode(piece) for piece in pieces]
        else:
            results = joblib.Parallel(n_jobs = self.n_jobs)(
                joblib.delayed(self._encode)(piece) for piece in pieces)
        return np.vstack(results)

    def _to_frame(
        self,
        X: Any,  # noqa: N803
        fitting: bool = False) -> pd.DataFrame:
        """Returns `X` as a `pandas.DataFrame`, checking its columns.

        An array's columns are named "x0", "x1", and so on, as in
        scikit-learn.

        Args:
            X: rows of data.
            fitting: whether `X` is the training rows, whose columns are
                recorded. Defaults to `False`.

        Returns:
            The rows as a `pandas.DataFrame`.

        Raises:
            TypeError: if `X` is a sparse array.
            ValueError: if `X` is not two-dimensional, has complex numbers,
                has no rows or columns, or has a different number of
                columns, or other names, than the training rows.

        """
        if sparse.issparse(X):
            raise TypeError(
                'Sparse data was passed for X, but dense data is required. '
                "Use '.toarray()' to convert it to a dense array.")
        if isinstance(X, pd.DataFrame):
            frame = X
        else:
            values = np.asarray(X)
            if values.ndim != 2:  # noqa: PLR2004
                raise ValueError(
                    f'X must have 2 dimensions, but it has {values.ndim}. '
                    'Reshape your data with array.reshape(-1, 1) for a '
                    'single feature or array.reshape(1, -1) for a single '
                    'sample.')
            frame = pd.DataFrame(
                values,
                columns = [f'x{index}' for index in range(values.shape[1])])
            frame = frame.infer_objects()
        if any(pd.api.types.is_complex_dtype(kind) for kind in frame.dtypes):
            raise ValueError('Complex data not supported')
        if frame.shape[1] == 0:
            raise ValueError(
                f'0 feature(s) (shape={frame.shape}) while a minimum of 1 is '
                'required.')
        if len(frame) == 0:
            raise ValueError(
                f'0 sample(s) (shape={frame.shape}) while a minimum of 1 is '
                'required.')
        if fitting:
            self.n_features_in_ = frame.shape[1]
            if isinstance(X, pd.DataFrame):
                self.feature_names_in_ = np.asarray(
                    [str(column) for column in X.columns],
                    dtype = object)
            elif hasattr(self, 'feature_names_in_'):
                del self.feature_names_in_
            return frame
        if frame.shape[1] != self.n_features_in_:
            raise ValueError(
                f'X has {frame.shape[1]} features, but '
                f'{type(self).__name__} is expecting {self.n_features_in_} '
                'features as input.')
        missing = [column for column in self.cols_
                   if column not in frame.columns]
        if missing:
            raise ValueError(f'The columns {missing} are not in X')
        return frame

    """ Dunder Methods """

    def __sklearn_tags__(self) -> Any:
        """Returns scikit-learn's tags, which say what data is accepted.

        Returns:
            The tags of a transformer that accepts missing values, strings,
                and categories, does not need a label, and returns floats
                whatever the type of its input.

        """
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.string = True
        tags.input_tags.categorical = True
        tags.target_tags.required = False
        if tags.transformer_tags is not None:
            tags.transformer_tags.preserves_dtype = []
        return tags


""" Private Functions """


def _mode_shares(features: np.ndarray) -> np.ndarray:
    """Returns the share of rows with each feature's most common value.

    Args:
        features: array with a row for each row of data and a column for
            each feature.

    Returns:
        The share of the rows that have the most common value of each
            feature (1 for a feature with one value).

    """
    if len(features) == 0:
        return np.zeros(features.shape[1])
    ordered = np.sort(features, axis = 0)
    changes = np.diff(ordered, axis = 0) != 0
    shares = np.empty(features.shape[1])
    for column in range(features.shape[1]):
        edges = np.flatnonzero(changes[:, column]) + 1
        runs = np.diff(np.concatenate([[0], edges, [len(ordered)]]))
        shares[column] = runs.max() / len(ordered)
    return shares
