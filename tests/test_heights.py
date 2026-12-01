"""Tests of `topcode.ColumnHeights`."""

from __future__ import annotations

from typing import Any

import category_encoders
import numpy as np
import pandas as pd
import pytest

import topcode


def test_kinds(mixed: pd.DataFrame) -> None:
    """Tests that each type of column is recognized.

    Args:
        mixed: rows with columns of several types.

    """
    heights = topcode.ColumnHeights().fit(mixed)
    assert heights.kinds_['n0'] == 'numeric'
    assert heights.kinds_['group'] == 'categorical'
    assert heights.kinds_['flag'] == 'boolean'
    assert heights.kinds_['when'] == 'datetime'
    assert heights.columns_ == [str(column) for column in mixed.columns]


def test_standard_scale(mixed: pd.DataFrame) -> None:
    """Tests that "standard" heights have a mean of 0 and a deviation of 1.

    Args:
        mixed: rows with columns of several types.

    """
    values = topcode.ColumnHeights().fit_transform(mixed)
    assert values.shape == mixed.shape
    assert np.allclose(np.nanmean(values, axis = 0), 0.0)
    assert np.allclose(np.nanstd(values, axis = 0), 1.0)
    assert np.isnan(values[3, 4])
    assert np.isnan(values[5, list(mixed.columns).index('group')])


@pytest.mark.parametrize('scale', ['minmax', 'rank'])
def test_bounded_scales(mixed: pd.DataFrame, scale: str) -> None:
    """Tests that "minmax" and "rank" heights are between 0 and 1.

    Args:
        mixed: rows with columns of several types.
        scale: the scale to test.

    """
    values = topcode.ColumnHeights(scale = scale).fit_transform(mixed)
    assert np.nanmin(values) >= 0.0
    assert np.nanmax(values) <= 1.0


def test_unknown_scale(mixed: pd.DataFrame) -> None:
    """Tests that an unknown scale raises an error.

    Args:
        mixed: rows with columns of several types.

    """
    with pytest.raises(ValueError, match = 'scale must be one of'):
        scale: Any = 'loud'
        topcode.ColumnHeights(scale = scale).fit(mixed)


def test_frequencies() -> None:
    """Tests that categories become their share and unseen ones become 0."""
    train = pd.DataFrame({'group': ['a', 'a', 'a', 'b']})
    heights = topcode.ColumnHeights(scale = 'none').fit(train)
    test = pd.DataFrame({'group': ['a', 'b', 'z', None]})
    values = heights.transform(test)[:, 0]
    assert values[:3].tolist() == [0.75, 0.25, 0.0]
    assert np.isnan(values[3])


def test_pre_encoder(mixed: pd.DataFrame, labels: pd.Series) -> None:
    """Tests that a `pre_encoder` from category_encoders is used.

    Args:
        mixed: rows with columns of several types.
        labels: the label of each row.

    """
    heights = topcode.ColumnHeights(
        pre_encoder = category_encoders.OneHotEncoder(use_cat_names = True))
    values = heights.fit_transform(mixed, labels)
    assert any(name.startswith('group_') for name in heights.columns_)
    assert values.shape[1] == len(heights.columns_)
    assert 'group' not in heights.columns_
