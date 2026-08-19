# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.smaa import central_kbr_weights, central_weights, kbr_acceptability, rank_acceptability


def test_kbr_acceptability_first_rank_equals_acceptability(simulation):
    assert np.allclose(kbr_acceptability(simulation, k=1), rank_acceptability(simulation)[:, 0])


def test_kbr_acceptability_is_cumulative(simulation):
    cumulative = kbr_acceptability(simulation)
    assert cumulative.shape == (6, 6)
    assert np.all(np.diff(cumulative, axis=1) >= -1e-12)
    assert np.allclose(cumulative[:, -1], 1)


def test_kbr_acceptability_matches_the_partial_sums(simulation):
    indices = rank_acceptability(simulation)
    assert np.allclose(kbr_acceptability(simulation, k=3), indices[:, :3].sum(axis=1))


def test_kbr_acceptability_out_of_range_error(simulation):
    with raises(ValueError):
        kbr_acceptability(simulation, k=99)


def test_central_kbr_weights_first_rank_matches_central_weights(simulation):
    assert np.allclose(central_kbr_weights(simulation, k=1), central_weights(simulation), equal_nan=True)


def test_central_kbr_weights_shape_and_normalisation(simulation):
    weights = central_kbr_weights(simulation, k=3)
    assert weights.shape == (6, 5)
    defined = ~np.isnan(weights).any(axis=1)
    assert np.allclose(weights[defined].sum(axis=1), 1)


def test_central_kbr_weights_defined_for_all_alternatives_at_full_k(simulation):
    weights = central_kbr_weights(simulation, k=6)
    assert not np.isnan(weights).any()
    # accepting every rank means averaging the whole weight sample, i.e. the simplex barycentre
    assert np.allclose(weights, 1 / 5, atol=0.02)


def test_central_kbr_weights_requires_history(matrix, types):
    from pymcdm.methods import TOPSIS

    from pysensmcda.smaa import simulate

    result = simulate(TOPSIS(), matrix, types, num_samples=100, store="accumulate", seed=0)
    with raises(ValueError):
        central_kbr_weights(result)
