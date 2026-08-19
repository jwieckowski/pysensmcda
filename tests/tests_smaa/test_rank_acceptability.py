# Copyright (c) 2026 Bartosz Paradowski

import numpy as np

from pysensmcda.smaa import rank_acceptability


def test_rank_acceptability_matches_the_container(simulation):
    assert np.allclose(rank_acceptability(simulation), simulation.rank_acceptability())


def test_rank_acceptability_is_doubly_stochastic(simulation):
    indices = rank_acceptability(simulation)
    assert np.allclose(indices.sum(axis=1), 1)
    assert np.allclose(indices.sum(axis=0), 1)


def test_rank_acceptability_standard_errors(simulation):
    indices, errors = rank_acceptability(simulation, standard_error=True)
    assert errors.shape == indices.shape
    expected = np.sqrt(indices * (1 - indices) / simulation.n_samples)
    assert np.allclose(errors, expected)
    assert errors.max() <= 1 / (2 * np.sqrt(simulation.n_samples)) + 1e-12


def test_rank_acceptability_standard_error_shrinks_with_sample_size(matrix, types):
    from pymcdm.methods import TOPSIS

    from pysensmcda.smaa import simulate

    small = rank_acceptability(simulate(TOPSIS(), matrix, types, num_samples=500, seed=0), standard_error=True)[1]
    large = rank_acceptability(simulate(TOPSIS(), matrix, types, num_samples=5000, seed=0), standard_error=True)[1]
    assert large.max() < small.max()
