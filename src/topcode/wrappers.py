"""Encoders that build on the features of another encoder.

A shape encoder describes each row by itself. The encoders here add what
one row cannot show alone:

* `LayoutEnsembleEncoder` averages an encoder's features over several
  layouts of the columns, so that the features depend less on one
  arbitrary placement of columns that have no natural places.
* `ShapeNeighborsEncoder` compares each row's shape with the shapes of the
  training rows: how far it is from the nearest of them and, given a
  label, which labels the nearest shapes have.

Contents:
    LayoutEnsembleEncoder: averages an encoder's features over several
        jittered layouts of the columns.
    ShapeNeighborsEncoder: adds how each row's shape compares with the
        nearest shapes of the training rows.

"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from . import base, composite, scaffolds


@dataclasses.dataclass(repr = False, eq = False, kw_only = True)
# scikit-learn has no type hints, so its classes are `Any` to mypy.
class _ShapeWrapper(
    TransformerMixin,  # type: ignore[no-any-unimported]
    BaseEstimator):  # type: ignore[no-any-unimported]
    """Base class for encoders that build on another encoder's features.

    Args:
        encoder: the encoder whose features are used, which is cloned
            before it is fitted. Defaults to `None`, which uses a
            `TopologyEncoder` with its defaults.
        return_df: whether `transform` returns a `pandas.DataFrame` (instead
            of a `numpy.ndarray`). Defaults to `True`.

    """

    encoder: Any = None
    return_df: bool = True

    """ Public Methods """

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
        check_is_fitted(self, 'names_')
        return np.asarray(
            [str(column) for column in self.passthrough_] + self.names_,
            dtype = object)

    """ Private Methods """

    def _new_encoder(self) -> Any:
        """Returns an unfitted copy of the encoder, returning frames.

        Returns:
            A clone of `encoder` (or a new `TopologyEncoder`).

        """
        encoder = (
            composite.TopologyEncoder() if self.encoder is None
            else clone(self.encoder))
        return encoder.set_params(return_df = True)

    def _record_inputs(self, encoder: Any) -> None:
        """Copies the fitted encoder's record of the training columns.

        Args:
            encoder: a fitted encoder.

        """
        self.n_features_in_ = encoder.n_features_in_
        if hasattr(encoder, 'feature_names_in_'):
            self.feature_names_in_ = encoder.feature_names_in_
        elif hasattr(self, 'feature_names_in_'):
            del self.feature_names_in_
        self.passthrough_ = list(encoder.passthrough_)

    def _split(self, output: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Splits an encoder's output into the kept columns and features.

        Args:
            output: what a fitted encoder's `transform` returned.

        Returns:
            The kept columns and the features, as floats.

        """
        count = len(self.passthrough_)
        kept = output.iloc[:, :count]
        features = output.iloc[:, count:].to_numpy(dtype = float)
        return kept, features

    def _combine(
        self,
        kept: pd.DataFrame,
        features: np.ndarray) -> pd.DataFrame | np.ndarray:
        """Joins the kept columns and the features into the output.

        Args:
            kept: the kept columns, with the index of the rows.
            features: the features, with a column for each of `names_`.

        Returns:
            The output, as a `pandas.DataFrame` or, if `return_df` is
                `False`, as an array.

        """
        frame = pd.DataFrame(
            features,
            index = kept.index,
            columns = self.names_)
        output = pd.concat([kept, frame], axis = 1)
        output.columns = self.get_feature_names_out()
        return output if self.return_df else output.to_numpy()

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


@dataclasses.dataclass(repr = False, eq = False, kw_only = True)
class LayoutEnsembleEncoder(_ShapeWrapper):
    """Averages an encoder's features over several jittered layouts.

    When columns have no natural places, the learned scaffold is one of
    many reasonable placements, and a small change to it can change which
    columns are neighbors. This encoder fits the encoder once, then fits
    `n_layouts - 1` more copies whose columns are moved from the learned
    places by random amounts (with a standard deviation of `jitter` times
    the typical distance between neighboring columns), and returns the mean
    of each feature over all of them. The features have the same names as
    the encoder's.

    ```py
    encoder = topcode.LayoutEnsembleEncoder(
        encoder = topcode.GaussBonnetEncoder(per_column = True),
        n_layouts = 8)
    ```

    If the encoder has a `max_mode_share`, it is applied to the averaged
    features (not to each copy's), so that every copy has the same features.

    It also takes the parameters of its base class (`encoder` and
    `return_df`).

    Args:
        n_layouts: number of layouts, including the learned one. Defaults
            to 5.
        jitter: standard deviation of the moves, in units of the median
            distance between neighboring columns. Defaults to 0.25.
        random_state: seed of the moves. Defaults to `None`, which uses
            fresh randomness at each `fit`.

    Attributes:
        encoders_: the fitted copy of the encoder for each layout, the
            first with the learned layout.
        names_: names of the features.
        passthrough_: names of the columns kept in the output.
        kept_: whether each feature is kept (when the encoder has a
            `max_mode_share`), or `None` when every feature is kept.

    """

    n_layouts: int = 5
    jitter: float = 0.25
    random_state: int | None = None

    """ Public Methods """

    def fit(self, X: Any, y: Any = None) -> Self:  # noqa: N803
        """Fits a copy of the encoder for each layout.

        Args:
            X: the training rows, as a `pandas.DataFrame` or an array.
            y: the label of each training row, given to each copy. Defaults
                to `None`.

        Returns:
            The fitted encoder.

        Raises:
            ValueError: if `n_layouts` is less than 1 or `jitter` is
                negative.

        """
        if self.n_layouts < 1:
            raise ValueError(
                f'n_layouts must be at least 1, not {self.n_layouts}')
        if self.jitter < 0:
            raise ValueError(
                f'jitter must not be negative, not {self.jitter}')
        template = self._new_encoder()
        share = template.get_params().get('max_mode_share')
        if share is not None:
            template.set_params(max_mode_share = None)
        first = clone(template).fit(X, y)
        self._record_inputs(first)
        places = first.scaffold_.coordinates
        generator = np.random.default_rng(self.random_state)
        self.encoders_ = [first]
        for _ in range(self.n_layouts - 1):
            moved = places + generator.normal(
                scale = self.jitter,
                size = places.shape)
            copy = clone(template).set_params(layout = moved)
            self.encoders_.append(copy.fit(X, y))
        names = [str(name) for name in first.get_feature_names_out()]
        self.names_ = names[len(self.passthrough_):]
        self.kept_ = None
        if share is not None:
            if not 0.0 < share <= 1.0:
                raise ValueError(
                    'max_mode_share must be above 0 and at most 1, not '
                    f'{share}')
            _, features = self._average(X)
            self.kept_ = base._mode_shares(features) <= share
            self.names_ = [
                name for name, keep in zip(self.names_, self.kept_,
                                           strict = True) if keep]
        return self

    def transform(self, X: Any) -> pd.DataFrame | np.ndarray:  # noqa: N803
        """Replaces the chosen columns with the features, averaged.

        Args:
            X: rows with the columns seen by `fit`.

        Returns:
            The kept columns and then the mean of each feature over the
                layouts, as a `pandas.DataFrame` with the index of `X` or,
                if `return_df` is `False`, as an array.

        """
        check_is_fitted(self, 'encoders_')
        kept, features = self._average(X)
        if self.kept_ is not None:
            features = features[:, self.kept_]
        return self._combine(kept, features)

    """ Private Methods """

    def _average(self, X: Any) -> tuple[pd.DataFrame, np.ndarray]:  # noqa: N803
        """Returns the kept columns and every feature averaged over layouts.

        Args:
            X: rows with the columns seen by `fit`.

        Returns:
            The kept columns and the mean of every feature (before
                `kept_` is applied).

        """
        total: np.ndarray | None = None
        kept = pd.DataFrame()
        for encoder in self.encoders_:
            kept, features = self._split(encoder.transform(X))
            total = features if total is None else total + features
        assert total is not None  # noqa: S101
        return kept, total / len(self.encoders_)


@dataclasses.dataclass(repr = False, eq = False, kw_only = True)
class ShapeNeighborsEncoder(_ShapeWrapper):
    """Adds how each row's shape compares with the training rows' shapes.

    The features of a row's shape come only from that row. This encoder
    adds features that compare the shape with the shapes of the training
    rows, found by distance between the encoder's features after they are
    standardized:

    * `distance_mean` and `distance_min`: the mean and smallest distance to
      the `n_neighbors` nearest training shapes. They are large for an
      unusual shape.

    With a label `y` of classes at `fit`, for each class:

    * `share_<class>`: the share of the nearest training shapes that are of
      the class.
    * `distance_<class>`: the mean distance to the nearest training shapes
      of the class.

    With a numeric label (a regression), `target_mean` and `target_std`:
    the mean and standard deviation of the labels of the nearest shapes. A
    numeric label is read as classes if it has only whole numbers and at
    most 20 distinct values, unless `task` says otherwise.

    `fit_transform` leaves each training row out of its own neighbors, so
    that its features do not contain its own label (as scikit-learn's
    `TargetEncoder` does with cross fitting). So `fit_transform(X, y)` is
    not the same as `fit(X, y).transform(X)`, and in a pipeline, which
    calls `fit_transform`, the model learns from features that it can
    expect on new rows. Features of no neighbors are 0.

    It also takes the parameters of its base class (`encoder` and
    `return_df`).

    Args:
        n_neighbors: number of nearest training shapes compared. Defaults
            to 10.
        task: whether the label `y` is "classification" classes or
            "regression" numbers. Defaults to "auto", which guesses from
            the label.
        keep_shape_features: whether to keep the encoder's features in the
            output, before the comparisons. Defaults to `True`.
        prefix: what the name of each comparison starts with. Defaults to
            "neighbors".
        n_jobs: number of jobs used to find the neighbors, as in
            scikit-learn. Defaults to `None`.

    Attributes:
        encoder_: the fitted encoder.
        scaler_: the standardization of the encoder's features.
        task_: "classification", "regression", or `None` (no label).
        classes_: the classes of the label, for a classification.
        names_: names of the features.
        passthrough_: names of the columns kept in the output.

    """

    n_neighbors: int = 10
    task: Literal['auto', 'classification', 'regression'] = 'auto'
    keep_shape_features: bool = True
    prefix: str = 'neighbors'
    n_jobs: int | None = None

    """ Public Methods """

    def fit(self, X: Any, y: Any = None) -> Self:  # noqa: N803
        """Fits the encoder and records the training rows' shapes.

        Args:
            X: the training rows, as a `pandas.DataFrame` or an array.
            y: the label of each training row. Defaults to `None`, which
                adds only the distances.

        Returns:
            The fitted encoder.

        """
        self._learn(X, y)
        return self

    def fit_transform(
        self,
        X: Any,  # noqa: N803
        y: Any = None,
        **fit_params: Any) -> pd.DataFrame | np.ndarray:
        """Fits and encodes the training rows, each left out of its neighbors.

        Args:
            X: the training rows, as a `pandas.DataFrame` or an array.
            y: the label of each training row. Defaults to `None`.
            **fit_params: ignored. They are accepted for compatibility with
                scikit-learn.

        Returns:
            The output of `transform` for the training rows, with no row
                among its own neighbors.

        """
        kept, features = self._learn(X, y)
        return self._compare(kept, features, leave_out = True)

    def transform(self, X: Any) -> pd.DataFrame | np.ndarray:  # noqa: N803
        """Encodes rows and compares their shapes with the training shapes.

        Args:
            X: rows with the columns seen by `fit`.

        Returns:
            The kept columns, the encoder's features (if
                `keep_shape_features`), and the comparisons, as a
                `pandas.DataFrame` with the index of `X` or, if `return_df`
                is `False`, as an array.

        """
        check_is_fitted(self, 'encoder_')
        kept, features = self._split(self.encoder_.transform(X))
        return self._compare(kept, features, leave_out = False)

    """ Private Methods """

    def _learn(
        self,
        X: Any,  # noqa: N803
        y: Any) -> tuple[pd.DataFrame, np.ndarray]:
        """Fits the encoder and the neighbor searches.

        Args:
            X: the training rows.
            y: the label of each training row, or `None`.

        Returns:
            The kept columns and the encoder's features of the training
                rows.

        Raises:
            ValueError: if `n_neighbors` is less than 1, `task` is not a
                task, or `y` is not one column with a value for each row.

        """
        if self.n_neighbors < 1:
            raise ValueError(
                f'n_neighbors must be at least 1, not {self.n_neighbors}')
        if self.task not in ('auto', 'classification', 'regression'):
            raise ValueError(
                'task must be "auto", "classification", or "regression", '
                f'not {self.task!r}')
        encoder = self._new_encoder()
        output = encoder.fit_transform(X, y)
        self.encoder_ = encoder
        self._record_inputs(encoder)
        kept, features = self._split(output)
        shape_names = [
            str(name) for name in encoder.get_feature_names_out()][
                len(self.passthrough_):]
        self.scaler_ = StandardScaler().fit(features)
        points = self.scaler_.transform(features)
        self.points_ = points
        self.search_ = self._search(points)
        self.task_: Literal['classification', 'regression'] | None = None
        comparisons = ['distance_mean', 'distance_min']
        if y is not None:
            labels = np.asarray(y)
            if labels.ndim == 2 and labels.shape[1] == 1:  # noqa: PLR2004
                labels = labels[:, 0]
            if labels.ndim != 1 or len(labels) != len(points):
                raise ValueError(
                    'y must be one column with a value for each of the '
                    f'{len(points)} training rows')
            self.labels_ = labels
            task: str = self.task
            if task == 'auto':
                task = scaffolds._guess_task(labels)
            if task == 'regression':
                self.task_ = 'regression'
                comparisons.extend(['target_mean', 'target_std'])
            else:
                self.task_ = 'classification'
                self.classes_ = np.unique(labels)
                self.class_searches_ = [
                    self._search(points[labels == label])
                    for label in self.classes_]
                comparisons.extend(
                    f'share_{label}' for label in self.classes_)
                comparisons.extend(
                    f'distance_{label}' for label in self.classes_)
        named = [
            f'{self.prefix}_{name}' if self.prefix else name
            for name in comparisons]
        self.names_ = (shape_names if self.keep_shape_features else []) + named
        return kept, features

    def _search(self, points: np.ndarray) -> Any:
        """Returns a fitted search of some points, or `None` if there are none.

        Args:
            points: standardized features of training rows.

        Returns:
            The fitted `sklearn.neighbors.NearestNeighbors`.

        """
        if len(points) == 0:
            return None
        # A brute search finds distances by expanding |x - y|^2, whose
        # rounding depends on which rows are searched together, so the
        # distance of a row to its copy can be 0 or 1e-7. A ball tree
        # measures each distance directly, so a row encodes the same alone.
        return NearestNeighbors(
            algorithm = 'ball_tree',
            n_jobs = self.n_jobs).fit(points)

    def _compare(
        self,
        kept: pd.DataFrame,
        features: np.ndarray,
        leave_out: bool) -> pd.DataFrame | np.ndarray:
        """Compares the rows' shapes with the training shapes.

        Args:
            kept: the kept columns of the rows.
            features: the encoder's features of the rows.
            leave_out: whether the rows are the training rows, each of which
                is left out of its own neighbors.

        Returns:
            The output of `transform`.

        """
        points = self.scaler_.transform(features)
        own = np.arange(len(points)) if leave_out else None
        distances, indexes = _nearest(
            self.search_, points, self.n_neighbors, own)
        columns = [_mean(distances), _smallest(distances)]
        if self.task_ == 'regression':
            values = np.where(
                indexes >= 0,
                self.labels_.astype(float)[np.maximum(indexes, 0)],
                np.nan)
            columns.extend([_mean(values), _spread(values)])
        elif self.task_ == 'classification':
            found = np.where(
                indexes >= 0,
                np.searchsorted(self.classes_,
                                self.labels_[np.maximum(indexes, 0)]),
                -1)
            counts = np.maximum((indexes >= 0).sum(axis = 1), 1)
            for index in range(len(self.classes_)):
                columns.append((found == index).sum(axis = 1) / counts)
            for index, label in enumerate(self.classes_):
                members = np.flatnonzero(self.labels_ == label)
                if own is None:
                    local = None
                else:
                    position = np.full(len(self.labels_), -1)
                    position[members] = np.arange(len(members))
                    local = position[own]
                near, _ = _nearest(
                    self.class_searches_[index],
                    points,
                    self.n_neighbors,
                    local)
                columns.append(_mean(near))
        comparisons = np.column_stack(columns)
        if self.keep_shape_features:
            comparisons = np.column_stack([features, comparisons])
        return self._combine(kept, comparisons)


""" Private Functions """


def _nearest(
    search: Any,
    points: np.ndarray,
    count: int,
    own: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Finds the nearest training points to each point.

    Args:
        search: a fitted search of training points, or `None` if there are
            none.
        points: the points whose neighbors are found.
        count: number of neighbors to find.
        own: for each point, the index of the same row among the training
            points (-1 if it is not one of them), which is left out. Defaults
            to `None`, which leaves out nothing.

    Returns:
        The distance to each neighbor and its index among the training
            points, with a row for each point and `count` columns. Missing
            neighbors have a distance of `numpy.nan` and an index of -1.

    """
    rows = len(points)
    distances = np.full((rows, count), np.nan)
    indexes = np.full((rows, count), -1)
    if search is None or rows == 0:
        return distances, indexes
    available = search.n_samples_fit_
    asked = min(count + (own is not None), available)
    found_distances, found = search.kneighbors(points, asked)
    if own is not None:
        mine = found == own[:, None]
        # Moves each row's own point (if found) to the end, then drops the
        # last neighbor, so that it is never among the neighbors.
        order = np.argsort(mine, axis = 1, kind = 'stable')
        found = np.take_along_axis(found, order, axis = 1)
        found_distances = np.take_along_axis(found_distances, order, axis = 1)
        alone = np.take_along_axis(mine, order, axis = 1)
        found = np.where(alone, -1, found)
        found_distances = np.where(alone, np.nan, found_distances)
        if asked > count:
            found = found[:, :count]
            found_distances = found_distances[:, :count]
    width = found.shape[1]
    distances[:, :width] = found_distances
    indexes[:, :width] = found
    return distances, indexes


def _mean(values: np.ndarray) -> np.ndarray:
    """Returns the mean of each row, ignoring `numpy.nan` (0 if all are).

    Args:
        values: array with `numpy.nan` for missing values.

    Returns:
        The mean of each row.

    """
    counts = (~np.isnan(values)).sum(axis = 1)
    totals = np.nansum(values, axis = 1)
    return np.where(counts > 0, totals / np.maximum(counts, 1), 0.0)


def _smallest(values: np.ndarray) -> np.ndarray:
    """Returns the smallest of each row, ignoring `numpy.nan` (0 if all are).

    Args:
        values: array with `numpy.nan` for missing values.

    Returns:
        The smallest value of each row.

    """
    filled = np.where(np.isnan(values), np.inf, values)
    smallest = filled.min(axis = 1, initial = np.inf)
    return np.where(np.isfinite(smallest), smallest, 0.0)


def _spread(values: np.ndarray) -> np.ndarray:
    """Returns the standard deviation of each row, ignoring `numpy.nan`.

    Args:
        values: array with `numpy.nan` for missing values.

    Returns:
        The standard deviation of each row (0 if it has no values).

    """
    centers = _mean(values)
    squares = _mean((values - centers[:, None]) ** 2)
    return np.asarray(np.sqrt(squares))
