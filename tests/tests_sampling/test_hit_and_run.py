# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.sampling import hit_and_run, ordered_simplex, weight_constraints


def test_hit_and_run_unconstrained_is_on_simplex():
    weights = hit_and_run(4, num_samples=500, seed=0)
    assert weights.shape == (500, 4)
    assert np.allclose(weights.sum(axis=1), 1)
    assert np.all(weights >= -1e-9)


def test_hit_and_run_respects_bounds():
    constraints = weight_constraints(3, bounds={0: (0.4, 0.6)})
    weights = hit_and_run(3, num_samples=1000, constraints=constraints, seed=7)
    assert weights[:, 0].min() >= 0.4 - 1e-6
    assert weights[:, 0].max() <= 0.6 + 1e-6


def test_hit_and_run_respects_order():
    constraints = weight_constraints(3, order=[0, 1, 2])
    weights = hit_and_run(3, num_samples=1000, constraints=constraints, seed=3)
    assert np.all(np.diff(weights, axis=1) <= 1e-6)


def test_hit_and_run_matches_analytic_ordered_sampler():
    # the constrained chain must reproduce the distribution the analytic sampler draws exactly
    constraints = weight_constraints(3, order=[0, 1, 2])
    chain = hit_and_run(3, num_samples=20000, constraints=constraints, seed=3)
    analytic = ordered_simplex(3, num_samples=20000, seed=3)
    assert np.allclose(chain.mean(axis=0), analytic.mean(axis=0), atol=0.01)


def test_hit_and_run_single_criterion():
    assert np.array_equal(hit_and_run(1, num_samples=5), np.ones((5, 1)))


def test_hit_and_run_reproducible():
    assert np.allclose(hit_and_run(3, 100, seed=1), hit_and_run(3, 100, seed=1))


def test_hit_and_run_empty_region_error():
    constraints = weight_constraints(3, bounds={0: (0.8, None), 1: (0.8, None)})
    with raises(ValueError):
        hit_and_run(3, num_samples=10, constraints=constraints, seed=0)
