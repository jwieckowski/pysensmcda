# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pymcdm.methods import TOPSIS, VIKOR
from pytest import raises

from pysensmcda.sampling import uniform_simplex
from pysensmcda.smaa import SimulationResult, simulate


def test_simulate_returns_simulation_result(simulation):
    assert isinstance(simulation, SimulationResult)
    assert simulation.n_samples == 2000
    assert simulation.n_alternatives == 6
    assert simulation.n_criteria == 5


def test_simulate_stores_history_by_default(simulation):
    assert simulation.stores_history
    assert simulation.weights.shape == (2000, 5)
    assert simulation.preferences.shape == (2000, 6)
    assert simulation.rankings.shape == (2000, 6)


def test_simulate_accumulate_mode_drops_history(matrix, types):
    result = simulate(TOPSIS(), matrix, types, num_samples=500, store="accumulate", seed=0)
    assert not result.stores_history
    assert result.rankings is None
    assert result.rank_counts.shape == (6, 6)  # counters do not depend on the number of samples


def test_simulate_rank_counts_sum_to_the_sample_size(simulation):
    assert np.allclose(simulation.rank_counts.sum(axis=1), simulation.n_samples)


def test_simulate_reads_ranking_direction_from_the_method(matrix, types):
    assert simulate(TOPSIS(), matrix, types, num_samples=100, seed=0).reverse_ranking is True
    assert simulate(VIKOR(), matrix, types, num_samples=100, seed=0).reverse_ranking is False


def test_simulate_explicit_direction_overrides_the_method(matrix, types):
    result = simulate(TOPSIS(), matrix, types, num_samples=100, reverse_ranking=False, seed=0)
    assert result.reverse_ranking is False


def test_simulate_accepts_presampled_weights(matrix, types):
    weights = uniform_simplex(5, num_samples=300, seed=1)
    result = simulate(TOPSIS(), matrix, types, weights=weights, seed=0)
    assert result.n_samples == 300
    assert np.array_equal(result.weights, weights)


def test_simulate_single_weight_vector_is_repeated(matrix, types, matrix_samples):
    result = simulate(
        TOPSIS(), matrix, types, weights=np.ones(5) / 5, num_samples=2000, matrix_samples=matrix_samples, seed=0
    )
    assert result.n_samples == 2000
    assert np.allclose(result.weights, 1 / 5)


def test_simulate_with_uncertain_criteria(matrix, types, matrix_samples):
    result = simulate(TOPSIS(), matrix, types, num_samples=2000, matrix_samples=matrix_samples, seed=0)
    assert result.meta["deterministic_matrix"] is False
    assert result.rankings.shape == (2000, 6)


def test_simulate_is_reproducible(matrix, types):
    first = simulate(TOPSIS(), matrix, types, num_samples=200, seed=42)
    second = simulate(TOPSIS(), matrix, types, num_samples=200, seed=42)
    assert np.array_equal(first.rankings, second.rankings)


def test_simulate_parallel_matches_sequential(matrix, types):
    sequential = simulate(TOPSIS(), matrix, types, num_samples=300, seed=3)
    parallel = simulate(TOPSIS(), matrix, types, num_samples=300, n_jobs=2, seed=3)
    assert np.allclose(sequential.preferences, parallel.preferences)


def test_simulate_dominating_alternative_always_wins(types):
    matrix = np.array([[9.0, 9.0, 9.0, 9.0, 9.0], [1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 1.0, 1.0, 1.0, 1.0]])
    result = simulate(TOPSIS(), matrix, types, num_samples=500, seed=0)
    assert np.isclose(result.rank_acceptability()[0, 0], 1.0)


def test_simulate_invalid_store_error(matrix, types):
    with raises(ValueError):
        simulate(TOPSIS(), matrix, types, num_samples=10, store="everything")


def test_simulate_invalid_types_error(matrix):
    with raises(ValueError):
        simulate(TOPSIS(), matrix, np.zeros(5), num_samples=10)


def test_simulate_mismatched_weights_error(matrix, types):
    with raises(ValueError):
        simulate(TOPSIS(), matrix, types, weights=uniform_simplex(3, 100))


def test_simulate_two_dimensional_matrix_samples_error(matrix, types):
    with raises(ValueError):
        simulate(TOPSIS(), matrix, types, num_samples=10, matrix_samples=matrix)
