# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.eors import kde_modes


def test_kde_modes_shape_and_range(eors_results):
    modes, kdes = kde_modes(eors_results.preferences)
    assert modes.shape == (6,)
    assert len(kdes) == 6
    assert np.all(modes >= eors_results.preferences.min(axis=0) - 1e-6)
    assert np.all(modes <= eors_results.preferences.max(axis=0) + 1e-6)


def test_kde_modes_recovers_a_known_peak():
    rng = np.random.default_rng(0)
    values = rng.normal(0.7, 0.05, size=(4000, 1))
    modes, _ = kde_modes(values)
    assert np.isclose(modes[0], 0.7, atol=0.02)


def test_kde_modes_grid_and_local_agree_on_unimodal_data():
    values = np.random.default_rng(3).normal(0.5, 0.08, size=(5000, 1))
    grid, _ = kde_modes(values, mode_search="grid")
    local, _ = kde_modes(values, mode_search="local")
    assert np.allclose(grid, local, atol=1e-6)


def test_kde_modes_grid_finds_the_dominant_peak_of_a_multimodal_density():
    # a local optimiser started from the mean climbs to whichever peak is nearest, which need not
    # be the dominant one; here the mean sits at 0.37, between a minor peak at 0.5 and the
    # dominant one at 0.1
    rng = np.random.default_rng(3)
    values = np.concatenate(
        [rng.normal(0.1, 0.02, 5000), rng.normal(0.5, 0.02, 2000), rng.normal(0.9, 0.02, 2000)]
    ).reshape(-1, 1)
    grid, _ = kde_modes(values, mode_search="grid")
    local, _ = kde_modes(values, mode_search="local")
    assert np.isclose(grid[0], 0.1, atol=0.02)
    assert np.isclose(local[0], 0.5, atol=0.02)


def test_kde_modes_grid_is_reproducible(eors_results):
    first, _ = kde_modes(eors_results.preferences)
    second, _ = kde_modes(eors_results.preferences)
    assert np.array_equal(first, second)


def test_kde_modes_constant_preference_needs_no_density():
    modes, kdes = kde_modes(np.full((100, 2), 0.5))
    assert np.allclose(modes, 0.5)
    assert kdes[0] is None


def test_kde_modes_refine_improves_on_grid_resolution():
    rng = np.random.default_rng(2)
    values = rng.normal(0.5, 0.1, size=(3000, 1))
    coarse, _ = kde_modes(values, grid_size=10, refine=False)
    refined, _ = kde_modes(values, grid_size=10, refine=True)
    assert not np.isclose(coarse[0], refined[0], atol=1e-9)


def test_kde_modes_three_dimensional_error():
    with raises(ValueError):
        kde_modes(np.zeros((2, 2, 2)))


def test_kde_modes_unknown_search_error(eors_results):
    with raises(ValueError):
        kde_modes(eors_results.preferences, mode_search="newton")
