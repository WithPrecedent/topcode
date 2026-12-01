"""Tests of the encoders that build on another encoder's features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import topcode

# Columns of `mixed` that are not numbers.
_LABELS: list[str] = ['group', 'when']


def test_one_layout_matches_encoder(mixed: pd.DataFrame) -> None:
    """Tests that an ensemble of one layout is the encoder itself.

    Args:
        mixed: rows with columns of several types.

    """
    inner = topcode.GaussBonnetEncoder(per_column = True)
    ensemble = topcode.LayoutEnsembleEncoder(encoder = inner, n_layouts = 1)
    pd.testing.assert_frame_equal(
        ensemble.fit_transform(mixed),
        inner.fit_transform(mixed))


def test_layout_ensemble(mixed: pd.DataFrame) -> None:
    """Tests that several layouts are averaged, reproducibly.

    Args:
        mixed: rows with columns of several types.

    """
    inner = topcode.MorseSmaleEncoder(
        cols = [f'n{index}' for index in range(6)])
    single = inner.fit_transform(mixed)
    first = topcode.LayoutEnsembleEncoder(
        encoder = inner,
        n_layouts = 4,
        jitter = 0.5,
        random_state = 0)
    output = first.fit_transform(mixed)
    assert list(output.columns) == list(single.columns)
    assert len(first.encoders_) == 4  # noqa: PLR2004
    layouts = [encoder.scaffold_.coordinates for encoder in first.encoders_]
    assert not np.allclose(layouts[0], layouts[1])
    second = topcode.LayoutEnsembleEncoder(
        encoder = inner,
        n_layouts = 4,
        jitter = 0.5,
        random_state = 0)
    pd.testing.assert_frame_equal(output, second.fit_transform(mixed))
    pd.testing.assert_series_equal(output['group'], mixed['group'])


def test_layout_ensemble_filter(mixed: pd.DataFrame) -> None:
    """Tests that `max_mode_share` is applied to the averaged features.

    Args:
        mixed: rows with columns of several types.

    """
    ensemble = topcode.LayoutEnsembleEncoder(
        encoder = topcode.MorseSmaleEncoder(max_mode_share = 0.9),
        n_layouts = 3,
        random_state = 0)
    output = ensemble.fit_transform(mixed)
    assert ensemble.kept_ is not None
    assert output.shape[1] == ensemble.kept_.sum()
    with pytest.raises(ValueError, match = 'n_layouts'):
        topcode.LayoutEnsembleEncoder(n_layouts = 0).fit(mixed)


def test_neighbors_classification(
    mixed: pd.DataFrame,
    labels: pd.Series) -> None:
    """Tests the comparisons with the nearest shapes for classes.

    Args:
        mixed: rows with columns of several types.
        labels: the label of each row.

    """
    encoder = topcode.ShapeNeighborsEncoder(
        encoder = topcode.SpectralEncoder(),
        n_neighbors = 5,
        keep_shape_features = False)
    left_out = encoder.fit_transform(mixed, labels)
    assert list(left_out.columns) == [
        'neighbors_distance_mean', 'neighbors_distance_min',
        'neighbors_share_0', 'neighbors_share_1', 'neighbors_distance_0',
        'neighbors_distance_1']
    shares = left_out[['neighbors_share_0', 'neighbors_share_1']]
    assert np.allclose(shares.sum(axis = 1), 1.0)
    # Each training row is left out of its own neighbors, so none is at 0.
    assert (left_out['neighbors_distance_min'] > 0).all()
    included = encoder.transform(mixed)
    assert np.allclose(included['neighbors_distance_min'], 0.0)
    # A row's own class is at least as near when the row is included.
    own = np.where(
        labels == 0,
        included['neighbors_distance_0'],
        included['neighbors_distance_1'])
    own_left_out = np.where(
        labels == 0,
        left_out['neighbors_distance_0'],
        left_out['neighbors_distance_1'])
    assert (own <= own_left_out + 1e-12).all()


def test_neighbors_regression(mixed: pd.DataFrame) -> None:
    """Tests the comparisons for a numeric label, whole numbers included.

    Args:
        mixed: rows with columns of several types.

    """
    numbers = (mixed['n0'] * 100).round()
    encoder = topcode.ShapeNeighborsEncoder(n_neighbors = 3)
    output = encoder.fit_transform(mixed, numbers)
    assert encoder.task_ == 'regression'
    assert 'neighbors_target_mean' in output.columns
    assert 'curvature_euler' in output.columns
    assert np.isfinite(output.to_numpy(dtype = float)).all()
    forced = topcode.ShapeNeighborsEncoder(task = 'classification')
    forced.fit(mixed[['n0', 'n1', 'n2']], (numbers > 0).astype(int))
    assert forced.task_ == 'classification'
    unlabeled = topcode.ShapeNeighborsEncoder().fit(mixed)
    assert unlabeled.task_ is None


def test_neighbors_pipeline(mixed: pd.DataFrame, labels: pd.Series) -> None:
    """Tests the neighbor comparisons in a pipeline with a model.

    Args:
        mixed: rows with columns of several types.
        labels: the label of each row.

    """
    numeric = mixed.drop(columns = _LABELS)
    pipeline = make_pipeline(
        topcode.ShapeNeighborsEncoder(
            encoder = topcode.SpectralEncoder(),
            keep_shape_features = False),
        LogisticRegression(max_iter = 1000))
    pipeline.fit(numeric, labels)
    assert pipeline.score(numeric, labels) > 0.5  # noqa: PLR2004
