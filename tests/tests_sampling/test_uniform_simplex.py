# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.sampling import uniform_simplex


def test_uniform_simplex_shape_and_normalisation():
    weights = uniform_simplex(4, num_samples=500, seed=0)
    assert weights.shape == (500, 4)
    assert np.allclose(weights.sum(axis=1), 1)
    assert np.all(weights >= 0)


def test_uniform_simplex_is_uniform():
    # marginals of a uniform distribution on the simplex are Beta(1, n - 1), so E[w_j] = 1 / n
    weights = uniform_simplex(5, num_samples=200000, seed=1)
    assert np.allclose(weights.mean(axis=0), 1 / 5, atol=0.005)
    assert np.allclose(weights.var(axis=0), (5 - 1) / (5**2 * 6), atol=0.002)


def test_uniform_simplex_single_criterion():
    assert np.array_equal(uniform_simplex(1, num_samples=3), np.ones((3, 1)))


def test_uniform_simplex_reproducible():
    assert np.array_equal(uniform_simplex(3, 50, seed=7), uniform_simplex(3, 50, seed=7))


def test_uniform_simplex_type_error():
    with raises(TypeError):
        uniform_simplex(3.5, num_samples=10)


def test_uniform_simplex_value_error():
    with raises(ValueError):
        uniform_simplex(3, num_samples=0)
