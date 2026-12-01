"""Turns the columns of a dataset into heights on a common scale.

A row's shape is made by lifting each of its columns to a height, so every
column must first become a number:

| Column type | Number |
| --- | --- |
| Boolean | 0 or 1. |
| Numeric | Its value. |
| Datetime | Seconds since 1970-01-01 (in UTC, if it has a time zone). |
| Timedelta | Seconds. |
| Other (categories, text, objects) | Share of training rows with the value. |

A `pre_encoder` (such as an encoder from category_encoders) can turn the
columns of the last kind into numbers instead. The numbers are then rescaled
with statistics of the training rows, so that every column is measured in
the same units. Missing values stay missing (`numpy.nan`).

Contents:
    ColumnHeights: learns how to turn each column of a dataset into a height.

"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import clone

# The ways that `ColumnHeights` can rescale the columns.
_SCALES: tuple[str, ...] = ('standard', 'robust', 'minmax', 'rank', 'none')
# The start of the time that datetimes are counted from.
_EPOCH: pd.Timestamp = pd.Timestamp('1970-01-01')

Scale = Literal['standard', 'robust', 'minmax', 'rank', 'none']


@dataclasses.dataclass
class ColumnHeights:
    """Learns how to turn each column of a dataset into a height.

    `fit` learns, from the training rows, how to turn each column into a
    number (see the module's table) and how to rescale it. `transform` then
    returns a two-dimensional array of heights with a column for each
    vertex. Each column of the data is one vertex, except that a
    `pre_encoder` may turn a column into several (as one-hot encoding does).

    The `scale` choices are:

    * "standard": subtracts the mean and divides by the standard deviation.
    * "robust": subtracts the median and divides by the interquartile range.
    * "minmax": maps the training range onto 0 to 1.
    * "rank": the share of the training values that are at most the value
      (the empirical distribution function), from 0 to 1.
    * "none": leaves the numbers as they are.

    A column that does not vary in the training rows is only centered.

    Args:
        scale: how to rescale the columns. Defaults to "standard".
        pre_encoder: a transformer (with scikit-learn's `fit` and `transform`
            methods) that turns the columns that are not boolean, numeric,
            or times into numbers. It is fitted to those columns and the
            label. Defaults to `None`, which uses the share of the training
            rows with each value.

    Attributes:
        columns_: names of the vertices, in the order of the heights.
        kinds_: the kind of each column of the data ("boolean", "numeric",
            "datetime", "timedelta", or "categorical").
        encoder_: the fitted `pre_encoder`, or `None`.
        frequencies_: the share of the training rows with each value, for
            each categorical column that is not given to `pre_encoder`.
        centers_: the value subtracted from each vertex's numbers.
        spreads_: the value that each vertex's numbers are divided by.
        sorted_: the sorted training numbers of each vertex, when `scale`
            is "rank".
        means_: the mean height of each vertex in the training rows.

    """

    scale: Scale = 'standard'
    pre_encoder: Any = None

    """ Public Methods """

    def fit(self, x: pd.DataFrame, y: Any = None) -> ColumnHeights:
        """Learns how to turn each column of `x` into a height.

        Args:
            x: the training rows.
            y: the label of each training row, which is given to
                `pre_encoder`. Defaults to `None`.

        Returns:
            The fitted `ColumnHeights`.

        Raises:
            ValueError: if `scale` is not one of the choices.

        """
        if self.scale not in _SCALES:
            raise ValueError(
                f'scale must be one of {_SCALES}, not {self.scale!r}')
        self.kinds_ = {
            column: _find_kind(x[column]) for column in x.columns}
        categoricals = self._categoricals()
        self.encoder_ = None
        self.frequencies_ = {}
        if categoricals and self.pre_encoder is not None:
            self.encoder_ = clone(self.pre_encoder)
            self.encoder_.fit(x[categoricals], y)
        else:
            for column in categoricals:
                self.frequencies_[column] = x[column].value_counts(
                    normalize = True,
                    dropna = True).to_dict()
        numbers = self._to_numbers(x)
        self.columns_ = [str(column) for column in numbers.columns]
        self._fit_scale(numbers.to_numpy(dtype = float))
        heights = self._rescale(numbers.to_numpy(dtype = float))
        means = np.zeros(heights.shape[1])
        observed = ~np.isnan(heights).all(axis = 0)
        means[observed] = np.nanmean(heights[:, observed], axis = 0)
        self.means_ = means
        return self

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        """Returns the height of each vertex in each row of `x`.

        Args:
            x: rows with the columns that `ColumnHeights` was fitted to.

        Returns:
            Array with a row for each row of `x` and a column for each
                vertex. Missing values are `numpy.nan`.

        """
        numbers = self._to_numbers(x)
        return self._rescale(numbers.to_numpy(dtype = float))

    def fit_transform(self, x: pd.DataFrame, y: Any = None) -> np.ndarray:
        """Fits to `x` and returns the height of each vertex in each row.

        Args:
            x: the training rows.
            y: the label of each training row. Defaults to `None`.

        Returns:
            Array with a row for each row of `x` and a column for each
                vertex.

        """
        return self.fit(x, y).transform(x)

    """ Private Methods """

    def _categoricals(self) -> list[Any]:
        """Returns the names of the columns that are not numbers or times.

        Returns:
            Names of the categorical columns, in the order of the data.

        """
        return [
            column for column, kind in self.kinds_.items()
            if kind == 'categorical']

    def _to_numbers(self, x: pd.DataFrame) -> pd.DataFrame:
        """Turns every column of `x` into numbers.

        Args:
            x: rows with the columns that `ColumnHeights` was fitted to.

        Returns:
            A frame of floats with the index of `x`. Its columns are those
                of `x`, except that the categorical columns are replaced by
                the output of `encoder_` (at the end) if there is one.

        """
        numbers = {}
        for column, kind in self.kinds_.items():
            if kind == 'categorical':
                if self.encoder_ is None:
                    frequencies = self.frequencies_[column]
                    mapped = x[column].map(frequencies).astype(float)
                    # A value not seen in training has no training rows.
                    unseen = mapped.isna() & x[column].notna()
                    numbers[column] = mapped.mask(unseen, 0.0)
            else:
                numbers[column] = _convert(x[column], kind)
        frame = pd.DataFrame(numbers, index = x.index)
        if self.encoder_ is not None:
            encoded = self.encoder_.transform(x[self._categoricals()])
            if not isinstance(encoded, pd.DataFrame):
                names = _output_names(self.encoder_, encoded)
                encoded = pd.DataFrame(
                    np.asarray(encoded, dtype = float),
                    columns = names)
            encoded = encoded.set_axis(x.index, axis = 0)
            frame = pd.concat([frame, encoded.astype(float)], axis = 1)
        return frame

    def _fit_scale(self, numbers: np.ndarray) -> None:
        """Learns the statistics that `_rescale` uses.

        Args:
            numbers: the training numbers, with a column for each vertex.

        """
        width = numbers.shape[1]
        centers = np.zeros(width)
        spreads = np.ones(width)
        self.sorted_ = []
        for index in range(width):
            values = numbers[:, index]
            values = values[~np.isnan(values)]
            self.sorted_.append(np.sort(values))
            if values.size == 0 or self.scale in ('none', 'rank'):
                continue
            if self.scale == 'standard':
                center, spread = values.mean(), values.std()
            elif self.scale == 'robust':
                low, center, high = np.percentile(values, [25, 50, 75])
                spread = high - low
            else:
                center, spread = values.min(), values.max() - values.min()
            centers[index] = center
            spreads[index] = spread if spread > 0 else 1.0
        self.centers_ = centers
        self.spreads_ = spreads

    def _rescale(self, numbers: np.ndarray) -> np.ndarray:
        """Rescales the numbers of each vertex with the training statistics.

        Args:
            numbers: numbers with a column for each vertex.

        Returns:
            The heights, with the shape of `numbers`.

        """
        if self.scale != 'rank':
            return (numbers - self.centers_) / self.spreads_
        heights = np.full(numbers.shape, np.nan)
        for index, values in enumerate(self.sorted_):
            column = numbers[:, index]
            observed = ~np.isnan(column)
            if values.size == 0:
                heights[observed, index] = 0.0
                continue
            positions = np.searchsorted(values, column[observed], 'right')
            heights[observed, index] = positions / values.size
        return heights


""" Private Functions """


def _find_kind(column: pd.Series) -> str:
    """Returns the kind of values in `column`.

    Args:
        column: a column of data.

    Returns:
        "boolean", "numeric", "datetime", "timedelta", or "categorical".

    """
    if pd.api.types.is_bool_dtype(column):
        return 'boolean'
    if pd.api.types.is_datetime64_any_dtype(column):
        return 'datetime'
    if pd.api.types.is_timedelta64_dtype(column):
        return 'timedelta'
    if pd.api.types.is_numeric_dtype(column):
        return 'numeric'
    return 'categorical'


def _convert(column: pd.Series, kind: str) -> pd.Series:
    """Turns a column that is not categorical into floats.

    Args:
        column: a column of data.
        kind: the kind of `column` (see `_find_kind`).

    Returns:
        The column as floats, with `numpy.nan` for missing values.

    """
    if kind == 'datetime':
        if getattr(column.dt, 'tz', None) is not None:
            column = column.dt.tz_convert('UTC').dt.tz_localize(None)
        column = (column - _EPOCH).dt.total_seconds()
    elif kind == 'timedelta':
        column = column.dt.total_seconds()
    values = column.to_numpy(dtype = float, na_value = np.nan)
    return pd.Series(values, index = column.index)


def _output_names(encoder: Any, encoded: Any) -> list[str]:
    """Returns names for the columns made by a `pre_encoder`.

    Args:
        encoder: the fitted `pre_encoder`.
        encoded: what `encoder` returned.

    Returns:
        The names that `encoder` gives its output or, if it gives none,
            "encoded_0", "encoded_1", and so on.

    """
    if hasattr(encoder, 'get_feature_names_out'):
        try:
            return [str(name) for name in encoder.get_feature_names_out()]
        except (AttributeError, TypeError, ValueError):
            pass
    width = np.asarray(encoded).shape[1]
    return [f'encoded_{index}' for index in range(width)]
