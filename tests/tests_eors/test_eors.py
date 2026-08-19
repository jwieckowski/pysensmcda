# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pymcdm.methods import TOPSIS, VIKOR
from pytest import raises

from pysensmcda.eors import EORSResults, eors
from pysensmcda.sampling import simplex_grid, simplex_grid_size


def test_eors_returns_a_complete_result(eors_results):
    assert isinstance(eors_results, EORSResults)
    assert eors_results.preference.shape == (6,)
    assert eors_results.ranking.shape == (6,)
    assert eors_results.doc_aggregate.shape == (6,)
    assert eors_results.weights.shape[1] == 5
    assert eors_results.preferences.shape[1] == 6


def test_eors_ranking_is_a_permutation(eors_results):
    assert sorted(eors_results.ranking) == list(range(1, 7))


def test_eors_ranking_follows_the_representative_preference(eors_results):
    best = int(np.argmax(eors_results.preference))
    assert eors_results.ranking[best] == 1


def test_eors_exhausts_the_weight_grid(matrix, types):
    results = eors(TOPSIS(), matrix, types, step=0.25, exclude_zero_weights=False)
    assert len(results.weights) == simplex_grid_size(5, 0.25)


def test_eors_excludes_zero_weights_by_default(matrix, types):
    results = eors(TOPSIS(), matrix, types, step=0.1)
    assert np.all(results.weights > 0)
    assert len(results.weights) < simplex_grid_size(5, 0.1)


def test_eors_is_deterministic(matrix, types):
    first = eors(TOPSIS(), matrix, types, step=0.2)
    second = eors(TOPSIS(), matrix, types, step=0.2)
    assert np.array_equal(first.preference, second.preference)


def test_eors_break_ties_shifts_away_from_the_mode(matrix, types):
    with_ties = eors(TOPSIS(), matrix, types, step=0.1, break_ties=True)
    without = eors(TOPSIS(), matrix, types, step=0.1, break_ties=False)
    assert np.allclose(without.preference, without.modes)
    assert not np.allclose(with_ties.preference, with_ties.modes)


def test_eors_shift_is_bounded_by_half_the_band(matrix, types):
    results = eors(TOPSIS(), matrix, types, step=0.1, cri=0.1)
    assert np.all(np.abs(results.preference - results.modes) <= 0.05 + 1e-12)


def test_eors_cri_indices_match_the_band(eors_results):
    lower = eors_results.modes - eors_results.cri / 2
    upper = eors_results.modes + eors_results.cri / 2
    for i, indices in enumerate(eors_results.cri_indices):
        inside = eors_results.preferences[indices, i]
        assert np.all((inside >= lower[i] - 1e-12) & (inside <= upper[i] + 1e-12))


def test_eors_rankings_feed_the_robustness_metrics(eors_results):
    from pysensmcda.robustness import rs_coefficient

    assert eors_results.rankings.shape == eors_results.preferences.shape
    assert rs_coefficient(eors_results.rankings).shape == (6,)


def test_eors_accepts_a_custom_weight_sample(matrix, types):
    from pysensmcda.sampling import uniform_simplex

    weights = uniform_simplex(5, num_samples=400, seed=0)
    results = eors(TOPSIS(), matrix, types, weights=weights)
    assert np.array_equal(results.weights, weights)


def test_eors_reads_ranking_direction_from_the_method(matrix, types):
    results = eors(VIKOR(), matrix, types, step=0.2)
    assert results.ranking[int(np.argmin(results.preference))] == 1


def test_eors_works_with_any_mcda_method(matrix, types):
    results = eors(lambda m, w, t: m @ w, matrix, types, step=0.2)
    assert sorted(results.ranking) == list(range(1, 7))


def test_eors_dominating_alternative_ranks_first(types):
    matrix = np.array([[9.0] * 5, [1.0] * 5, [2.0] * 5])
    assert eors(TOPSIS(), matrix, types, step=0.2).ranking[0] == 1


def test_eors_grid_guard(matrix, types):
    with raises(ValueError):
        eors(TOPSIS(), matrix, types, step=0.001, max_points=1000)


def test_eors_coarse_grid_without_positive_vectors_error(matrix, types):
    with raises(ValueError, match="all-positive"):
        eors(TOPSIS(), matrix, types, step=1.0)


def test_eors_mismatched_weights_error(matrix, types):
    with raises(ValueError):
        eors(TOPSIS(), matrix, types, weights=simplex_grid(3, 0.25))
