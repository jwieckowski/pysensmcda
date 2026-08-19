# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.sampling import weight_constraints
from pysensmcda.smaa import (
    ExactAcceptabilityResults,
    exact_acceptability,
    exact_efficiency,
    exact_weight_bounds,
    simulate,
)

# two efficient alternatives and one convex-dominated one
MATRIX = np.array([[5.0, -1.5, 15.0, 4.0], [2.0, -6.7, 0.0, 1.0], [4.0, -3.4, 30.0, 3.5]])
TYPES = np.ones(4)


def test_exact_efficiency_detects_domination():
    efficient = exact_efficiency(MATRIX, TYPES)
    assert efficient.dtype == bool
    assert efficient[0] and efficient[2]
    assert not efficient[1]  # dominated on every criterion


def test_exact_efficiency_agrees_with_the_exact_polytope_dimensions():
    results = exact_acceptability(MATRIX, TYPES, weight_bounds=False)
    assert np.array_equal(results.efficient, exact_efficiency(MATRIX, TYPES))


def test_exact_acceptability_is_a_probability_distribution():
    results = exact_acceptability(MATRIX, TYPES)
    assert isinstance(results, ExactAcceptabilityResults)
    assert np.isclose(results.acceptability.sum(), 1)
    assert np.all(results.acceptability >= 0)


def test_exact_acceptability_matches_monte_carlo():
    # both routes answer the same question for an additive model with deterministic data, so
    # the simulation must converge to the exact volume ratio
    from pysensmcda.smaa._polytope import scale_utilities

    exact = exact_acceptability(MATRIX, TYPES, weight_bounds=False)
    utilities = scale_utilities(MATRIX, TYPES)
    estimated = simulate(
        lambda matrix, weights, types: matrix @ weights, utilities, TYPES, num_samples=100000, seed=0
    ).rank_acceptability()[:, 0]
    assert np.allclose(estimated, exact.acceptability, atol=0.01)


def test_exact_acceptability_carries_no_sampling_error():
    first = exact_acceptability(MATRIX, TYPES, weight_bounds=False)
    second = exact_acceptability(MATRIX, TYPES, weight_bounds=False)
    assert np.array_equal(first.acceptability, second.acceptability)


def test_exact_central_weights_are_feasible():
    results = exact_acceptability(MATRIX, TYPES, weight_bounds=False)
    defined = ~np.isnan(results.central_weights).any(axis=1)
    assert np.allclose(results.central_weights[defined].sum(axis=1), 1)
    assert np.all(results.central_weights[defined] >= -1e-9)


def test_exact_dominated_alternative_has_no_polytope():
    results = exact_acceptability(MATRIX, TYPES, weight_bounds=False)
    assert results.polytope_dimension[1] == -1
    assert np.isclose(results.acceptability[1], 0)


def test_exact_weight_bounds_bracket_the_central_weights():
    results = exact_acceptability(MATRIX, TYPES)
    defined = ~np.isnan(results.central_weights).any(axis=1)
    assert np.all(results.weight_min[defined] <= results.central_weights[defined] + 1e-9)
    assert np.all(results.weight_max[defined] >= results.central_weights[defined] - 1e-9)


def test_exact_weight_bounds_contain_the_sampled_bounds():
    # sample extremes can only shrink the true range, never exceed it
    from pysensmcda.smaa import weight_bounds
    from pysensmcda.smaa._polytope import scale_utilities

    exact_low, exact_high = exact_weight_bounds(MATRIX, TYPES)
    utilities = scale_utilities(MATRIX, TYPES)
    result = simulate(lambda matrix, weights, types: matrix @ weights, utilities, TYPES, num_samples=20000, seed=0)
    sampled_low, sampled_high = weight_bounds(result)
    defined = ~np.isnan(sampled_low).any(axis=1)
    assert np.all(sampled_low[defined] >= exact_low[defined] - 1e-6)
    assert np.all(sampled_high[defined] <= exact_high[defined] + 1e-6)


def test_exact_acceptability_with_preference_constraints():
    constrained = exact_acceptability(
        MATRIX, TYPES, constraints=weight_constraints(4, order=[0, 1, 2, 3]), weight_bounds=False
    )
    assert np.isclose(constrained.acceptability.sum(), 1)
    unconstrained = exact_acceptability(MATRIX, TYPES, weight_bounds=False)
    assert not np.allclose(constrained.acceptability, unconstrained.acceptability)


def test_exact_vertex_enumeration_guards_against_intractable_problems():
    # the guard sits on the fallback path, which is only reached for lower-dimensional polytopes
    # or when the hull routine gives up, so it is exercised directly rather than through the
    # public function
    from pysensmcda.smaa._polytope import _brute_force_vertices

    A = np.vstack([-np.eye(6), np.eye(6)])
    b = np.concatenate([np.zeros(6), np.ones(6)])
    with raises(ValueError, match="Monte Carlo"):
        _brute_force_vertices(A, b, max_combinations=10)


def test_exact_acceptability_handles_higher_dimensions_or_fails_cleanly(matrix, types):
    # five criteria are within reach; the point is that nothing silently returns garbage
    results = exact_acceptability(matrix, types, weight_bounds=False)
    assert np.isclose(results.acceptability.sum(), 1)


def test_exact_acceptability_single_criterion_error():
    with raises(ValueError):
        exact_acceptability(MATRIX[:, :1], np.ones(1))


def test_exact_acceptability_unknown_scaling_error():
    with raises(ValueError):
        exact_acceptability(MATRIX, TYPES, scaling="zscore")
