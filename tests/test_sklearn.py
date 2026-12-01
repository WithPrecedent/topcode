"""Tests that the encoders work as scikit-learn transformers."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.utils.estimator_checks import parametrize_with_checks

import topcode

# The reason that each of scikit-learn's checks is expected to fail: they
# fit data with fewer than 3 columns, which cannot make a shape.
_TOO_FEW: str = 'A shape needs at least 3 columns'
_EXPECTED_FAILURES: dict[str, str] = {
    'check_estimators_overwrite_params': _TOO_FEW,
    'check_estimators_fit_returns_self': _TOO_FEW,
    'check_readonly_memmap_input': _TOO_FEW,
    'check_fit_idempotent': _TOO_FEW,
    'check_fit_check_is_fitted': _TOO_FEW,
    'check_n_features_in': _TOO_FEW}
# The checks that `ShapeNeighborsEncoder` is also expected to fail, because
# its `fit_transform` leaves each row out of its own neighbors.
_LEFT_OUT: str = 'fit_transform leaves each row out of its neighbors'
_NEIGHBOR_FAILURES: dict[str, str] = {
    'check_transformer_general': _LEFT_OUT,
    'check_transformer_data_not_an_array': _LEFT_OUT}


def _expected_failures(estimator: Any) -> dict[str, str]:
    """Returns the checks that an encoder is expected to fail.

    Args:
        estimator: the encoder being checked.

    Returns:
        The name of each check and why it fails.

    """
    if isinstance(estimator, topcode.ShapeNeighborsEncoder):
        return _EXPECTED_FAILURES | _NEIGHBOR_FAILURES
    return _EXPECTED_FAILURES


@parametrize_with_checks(
    [
        topcode.TopologicalTraitsEncoder(),
        topcode.GaussBonnetEncoder(),
        topcode.DimensionStrataEncoder(),
        topcode.MorseSmaleEncoder(),
        topcode.SpectralEncoder(),
        topcode.TopologyEncoder(),
        topcode.TopologyEncoder(
            target_weight = 0.5,
            max_mode_share = 0.95,
            method_parameters = {
                'traits': {'per_column': True},
                'morse_smale': {'per_column': True}}),
        topcode.LayoutEnsembleEncoder(n_layouts = 2, random_state = 0),
        topcode.ShapeNeighborsEncoder()],
    expected_failed_checks = _expected_failures)
def test_estimator_checks(estimator: Any, check: Any) -> None:
    """Runs scikit-learn's checks of estimators.

    Args:
        estimator: the encoder.
        check: the check.

    """
    check(estimator)


def test_pipeline(mixed: pd.DataFrame, labels: pd.Series) -> None:
    """Tests an encoder in a pipeline with a model.

    Args:
        mixed: rows with columns of several types.
        labels: the label of each row.

    """
    pipeline = make_pipeline(
        topcode.TopologyEncoder(methods = ('spectral', 'gauss_bonnet')),
        LogisticRegression(max_iter = 1000))
    pipeline.fit(mixed, labels)
    assert pipeline.score(mixed, labels) > 0.5


def test_grid_search(mixed: pd.DataFrame, labels: pd.Series) -> None:
    """Tests tuning an encoder's parameters by grid search.

    Args:
        mixed: rows with columns of several types.
        labels: the label of each row.

    """
    pipeline = make_pipeline(
        topcode.SpectralEncoder(),
        LogisticRegression(max_iter = 1000))
    search = GridSearchCV(
        pipeline,
        {'spectralencoder__relief': [0.5, 2.0]},
        cv = 2)
    search.fit(mixed, labels)
    assert search.best_params_['spectralencoder__relief'] in (0.5, 2.0)


def test_column_transformer(mixed: pd.DataFrame) -> None:
    """Tests an encoder on some columns in a `ColumnTransformer`.

    Args:
        mixed: rows with columns of several types.

    """
    columns = ['n0', 'n1', 'n2', 'n3']
    transformer = ColumnTransformer(
        [('shape', topcode.MorseSmaleEncoder(), columns)],
        remainder = 'drop')
    transformer.set_output(transform = 'pandas')
    output = transformer.fit_transform(mixed)
    assert 'shape__morse_cells' in output.columns


def test_params_and_clone() -> None:
    """Tests getting, setting, and cloning parameters."""
    encoder = topcode.GaussBonnetEncoder(relief = 2.0, per_column = True)
    parameters = encoder.get_params()
    assert parameters['relief'] == 2.0
    assert parameters['per_column'] is True
    copy = clone(encoder)
    assert copy.get_params() == parameters
    copy.set_params(relief = 3.0)
    assert copy.relief == 3.0
    assert 'GaussBonnetEncoder' in repr(encoder)


def test_cols_and_passthrough(mixed: pd.DataFrame) -> None:
    """Tests encoding some columns and keeping the others.

    Args:
        mixed: rows with columns of several types.

    """
    encoder = topcode.SpectralEncoder(cols = ['n0', 'n1', 'n2', 'group'])
    output = encoder.fit_transform(mixed)
    for column in ['n3', 'n4', 'n5', 'flag', 'when']:
        assert column in output.columns
    for column in ['n0', 'n1', 'n2', 'group']:
        assert column not in output.columns
    kept = topcode.SpectralEncoder(
        cols = ['n0', 'n1', 'n2'],
        keep_original = True).fit_transform(mixed)
    assert 'n0' in kept.columns
    names = encoder.get_feature_names_out()
    assert list(names) == list(output.columns)
    with pytest.raises(ValueError, match = 'not in X'):
        topcode.SpectralEncoder(cols = ['nope']).fit(mixed)


def test_arrays() -> None:
    """Tests numpy input and output."""
    values = np.random.default_rng(3).normal(size = (50, 5))
    encoder = topcode.MorseSmaleEncoder(return_df = False)
    output = encoder.fit_transform(values)
    assert isinstance(output, np.ndarray)
    assert output.shape == (50, len(encoder.get_feature_names_out()))
    assert not hasattr(encoder, 'feature_names_in_')
    encoder.set_output(transform = 'pandas')
    assert isinstance(encoder.transform(values), pd.DataFrame)


def test_parallel(mixed: pd.DataFrame) -> None:
    """Tests that encoding in parallel pieces gives the same result.

    Args:
        mixed: rows with columns of several types.

    """
    single = topcode.TopologyEncoder().fit_transform(mixed)
    parallel = topcode.TopologyEncoder(
        n_jobs = 2,
        chunk_size = 37).fit_transform(mixed)
    pd.testing.assert_frame_equal(single, parallel)


def test_pickle(mixed: pd.DataFrame) -> None:
    """Tests that a fitted encoder can be pickled.

    Args:
        mixed: rows with columns of several types.

    """
    encoder = topcode.TopologyEncoder().fit(mixed)
    restored = pickle.loads(pickle.dumps(encoder))  # noqa: S301
    pd.testing.assert_frame_equal(
        encoder.transform(mixed),
        restored.transform(mixed))
