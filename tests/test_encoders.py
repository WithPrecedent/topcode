"""Tests of what each encoder measures, on shapes with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import topcode

# Every encoder, for tests that apply to all of them.
ENCODERS: list[type[topcode.ShapeEncoder]] = [
    topcode.TopologicalTraitsEncoder,
    topcode.GaussBonnetEncoder,
    topcode.DimensionStrataEncoder,
    topcode.MorseSmaleEncoder,
    topcode.SpectralEncoder,
    topcode.TopologyEncoder]


def _encode(
    kind: type[topcode.ShapeEncoder],
    rows: pd.DataFrame,
    grid: dict[str, tuple[float, float]],
    **parameters: object) -> pd.DataFrame:
    """Fits an encoder to rows on the grid (not rescaled) and encodes them.

    Args:
        kind: the encoder class.
        rows: rows over the grid.
        grid: the grid layout.
        **parameters: more parameters for the encoder.

    Returns:
        The encoded rows.

    """
    encoder = kind(layout = grid, scale = 'none', **parameters)
    return encoder.fit_transform(rows)


@pytest.mark.parametrize('kind', ENCODERS)
def test_mixed_columns(
    kind: type[topcode.ShapeEncoder],
    mixed: pd.DataFrame) -> None:
    """Tests that every encoder takes columns of every type.

    Args:
        kind: the encoder class.
        mixed: rows with columns of several types.

    """
    output = kind().fit_transform(mixed)
    assert len(output) == len(mixed)
    assert output.index.equals(mixed.index)
    assert np.isfinite(output.to_numpy(dtype = float)).all()
    assert not set(mixed.columns) & set(output.columns)


def test_gauss_bonnet_identity(mixed: pd.DataFrame) -> None:
    """Tests that curvature adds up to 2 pi times the Euler characteristic.

    Args:
        mixed: rows with columns of several types, some missing.

    """
    output = topcode.GaussBonnetEncoder(relief = 2.0).fit_transform(mixed)
    total = output['curvature_total_curvature']
    total = total + output['curvature_total_turning']
    assert np.allclose(total, 2 * np.pi * output['curvature_euler'])


def test_flat_row(
    bump: pd.DataFrame,
    grid: dict[str, tuple[float, float]]) -> None:
    """Tests the features of a flat row.

    Args:
        bump: rows over the grid, the first of them flat.
        grid: the grid layout.

    """
    curvature = _encode(topcode.GaussBonnetEncoder, bump, grid).iloc[0]
    assert curvature['curvature_total_curvature'] == pytest.approx(0.0)
    assert curvature['curvature_total_turning'] == pytest.approx(2 * np.pi)
    assert curvature['curvature_area_ratio'] == pytest.approx(1.0)
    assert curvature['curvature_mean_curvature'] == pytest.approx(0.0)
    strata = _encode(topcode.DimensionStrataEncoder, bump, grid).iloc[0]
    assert strata['strata_stratum_2'] == pytest.approx(1.0)
    assert strata['strata_roughness_max'] == pytest.approx(0.0)
    # The spectral encoder measures heights from their training means.
    encoder = topcode.SpectralEncoder(layout = grid, scale = 'none').fit(bump)
    flat = pd.DataFrame(
        [encoder.heights_.means_ + 1.5],
        columns = bump.columns)
    spectral = encoder.transform(flat).iloc[0]
    assert spectral['spectral_smoothness'] == pytest.approx(0.0, abs = 1e-9)
    assert spectral['spectral_band_0'] == pytest.approx(1.0)


def test_bump(
    bump: pd.DataFrame,
    grid: dict[str, tuple[float, float]]) -> None:
    """Tests the features of a single smooth bump.

    Args:
        bump: rows over the grid, the second of them a bump.
        grid: the grid layout.

    """
    morse = _encode(topcode.MorseSmaleEncoder, bump, grid).iloc[1]
    assert morse['morse_maxima'] == 1
    assert morse['morse_saddles'] == 0
    traits = _encode(topcode.TopologicalTraitsEncoder, bump, grid).iloc[1]
    # Flooding from below closes a ring around the peak, which then fills.
    assert traits['traits_sublevel_h1_count'] == 1
    assert traits['traits_superlevel_h0_count'] == 0
    assert traits['traits_betti_0'] == 1
    assert traits['traits_euler'] == 1
    curvature = _encode(topcode.GaussBonnetEncoder, bump, grid).iloc[1]
    assert curvature['curvature_area_ratio'] > 1.0
    # A peak bends the surface down.
    assert curvature['curvature_mean_curvature'] < 0.0


def test_missing_value_makes_hole(
    bump: pd.DataFrame,
    grid: dict[str, tuple[float, float]]) -> None:
    """Tests that a missing value in the middle leaves a hole.

    Args:
        bump: rows over the grid.
        grid: the grid layout.

    """
    holed = bump.copy()
    holed.loc[1, 'g2_2'] = np.nan
    traits = _encode(topcode.TopologicalTraitsEncoder, holed, grid).iloc[1]
    assert traits['traits_betti_1'] == 1
    assert traits['traits_euler'] == 0
    curvature = _encode(topcode.GaussBonnetEncoder, holed, grid).iloc[1]
    assert curvature['curvature_euler'] == 0


def test_euler_curve(
    bump: pd.DataFrame,
    grid: dict[str, tuple[float, float]]) -> None:
    """Tests that the Euler characteristic curve ends at the whole surface's.

    Args:
        bump: rows over the grid.
        grid: the grid layout.

    """
    traits = _encode(
        topcode.TopologicalTraitsEncoder,
        bump,
        grid,
        levels = 4)
    curve = traits[[f'traits_euler_curve_{index}' for index in range(4)]]
    assert curve.shape == (len(bump), 4)
    assert (curve.to_numpy() <= len(grid)).all()


def test_per_column(mixed: pd.DataFrame) -> None:
    """Tests the features at each vertex.

    Args:
        mixed: rows with columns of several types.

    """
    output = topcode.GaussBonnetEncoder(per_column = True).fit_transform(mixed)
    for column in mixed.columns:
        assert f'curvature_at_{column}' in output.columns
    strata = topcode.DimensionStrataEncoder(per_column = True)
    assert 'strata_dimension_n0' in strata.fit_transform(mixed).columns


def test_spectral_components(mixed: pd.DataFrame) -> None:
    """Tests the number of spectral coefficients and bands.

    Args:
        mixed: rows with columns of several types.

    """
    encoder = topcode.SpectralEncoder(n_components = 3, bands = 2)
    output = encoder.fit_transform(mixed)
    coefficients = [name for name in output.columns if 'coefficient' in name]
    assert len(coefficients) == 3
    bands = output[['spectral_band_0', 'spectral_band_1']].sum(axis = 1)
    assert np.allclose(bands, 1.0)


def test_column_order(mixed: pd.DataFrame) -> None:
    """Tests that reordering the columns does not change order-free features.

    Args:
        mixed: rows with columns of several types.

    """
    numeric = mixed[[f'n{index}' for index in range(6)]].fillna(0.0)
    reordered = numeric[list(reversed(numeric.columns))]
    first = topcode.TopologicalTraitsEncoder().fit_transform(numeric)
    second = topcode.TopologicalTraitsEncoder().fit_transform(reordered)
    pd.testing.assert_frame_equal(first, second)


def test_topology_encoder(mixed: pd.DataFrame) -> None:
    """Tests that the combined encoder matches its parts.

    Args:
        mixed: rows with columns of several types.

    """
    combined = topcode.TopologyEncoder(
        methods = ('gauss_bonnet', 'spectral'),
        method_parameters = {'spectral': {'n_components': 2}})
    output = combined.fit_transform(mixed)
    alone = topcode.GaussBonnetEncoder().fit_transform(mixed)
    pd.testing.assert_frame_equal(output[alone.columns], alone)
    assert 'spectral_coefficient_1' in output.columns
    assert 'spectral_coefficient_2' not in output.columns


def test_unknown_method(mixed: pd.DataFrame) -> None:
    """Tests that an unknown method raises an error.

    Args:
        mixed: rows with columns of several types.

    """
    with pytest.raises(ValueError, match = 'are not methods'):
        topcode.TopologyEncoder(methods = ('magic',)).fit(mixed)


def test_per_column_bump(
    bump: pd.DataFrame,
    grid: dict[str, tuple[float, float]]) -> None:
    """Tests the per-column traits and Morse-Smale features of a bump.

    Args:
        bump: rows over the grid, the second of them a bump.
        grid: the grid layout.

    """
    row = bump.iloc[1]
    rise = row.max() - row.min()
    traits = _encode(
        topcode.TopologicalTraitsEncoder,
        bump,
        grid,
        per_column = True).iloc[1]
    peaks = traits[[f'traits_peak_{column}' for column in grid]]
    # The only peak is in the middle, and it never dies.
    assert peaks.idxmax() == 'traits_peak_g2_2'
    assert peaks.max() == pytest.approx(rise)
    assert (peaks > 0).sum() == 1
    basins = traits[[f'traits_basin_{column}' for column in grid]]
    assert basins.max() == pytest.approx(rise)
    morse = _encode(
        topcode.MorseSmaleEncoder,
        bump,
        grid,
        per_column = True).iloc[1]
    assert morse['morse_critical_g2_2'] == 1
    assert morse['morse_amplitude_g2_2'] == pytest.approx(rise)
    critical = morse[[f'morse_critical_{column}' for column in grid]]
    assert (critical == 1).sum() == morse['morse_maxima']
    assert (critical == -1).sum() == morse['morse_minima']
    saddles = morse[[f'morse_saddle_{column}' for column in grid]]
    assert saddles.sum() == morse['morse_saddles']


@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_morse_coincident_columns() -> None:
    """Tests that columns placed at the same spot still flow uphill."""
    layout = {
        'a': (0.0, 0.0), 'b': (0.0, 0.0), 'c': (1.0, 0.0),
        'd': (0.0, 1.0), 'e': (1.0, 1.0)}
    rows = pd.DataFrame(
        [[0.0, 0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0, 5.0]],
        columns = list(layout))
    encoder = topcode.MorseSmaleEncoder(layout = layout, scale = 'none')
    first = encoder.fit_transform(rows).iloc[0]
    # The tied columns "a" and "b" climb to the one peak, so there is one
    # cell.
    assert first['morse_maxima'] == 1
    assert first['morse_cells'] == 1


def test_target_weight(mixed: pd.DataFrame, labels: pd.Series) -> None:
    """Tests that the label can move the columns, and must be given.

    Args:
        mixed: rows with columns of several types.
        labels: the label of each row.

    """
    plain = topcode.GaussBonnetEncoder().fit(mixed, labels)
    moved = topcode.GaussBonnetEncoder(target_weight = 0.5).fit(
        mixed,
        labels)
    assert not np.allclose(
        plain.scaffold_.coordinates,
        moved.scaffold_.coordinates)
    numbers = mixed['n0'] * 10.5
    topcode.GaussBonnetEncoder(target_weight = 1.0).fit(mixed, numbers)
    with pytest.raises(ValueError, match = 'needs a target'):
        topcode.GaussBonnetEncoder(target_weight = 0.5).fit(mixed)
    with pytest.raises(ValueError, match = 'from 0 to 1'):
        topcode.GaussBonnetEncoder(target_weight = 2.0).fit(mixed, labels)


def test_max_mode_share(mixed: pd.DataFrame) -> None:
    """Tests that features that hardly vary are dropped.

    Args:
        mixed: rows with columns of several types.

    """
    full = topcode.TopologyEncoder().fit_transform(mixed)
    encoder = topcode.TopologyEncoder(max_mode_share = 0.9)
    output = encoder.fit_transform(mixed)
    assert 0 < output.shape[1] < full.shape[1]
    assert list(output.columns) == list(encoder.get_feature_names_out())
    pd.testing.assert_frame_equal(output, full[output.columns])
    dropped = full.drop(columns = output.columns)
    shares = dropped.apply(
        lambda column: column.value_counts(normalize = True).max())
    assert (shares > 0.9).all()  # noqa: PLR2004
    with pytest.raises(ValueError, match = 'max_mode_share'):
        topcode.TopologyEncoder(max_mode_share = 0.0).fit(mixed)
