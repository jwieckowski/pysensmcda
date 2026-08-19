# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.sampling import ordered_simplex


def test_ordered_simplex_default_order_is_decreasing():
    weights = ordered_simplex(4, num_samples=500, seed=0)
    assert np.all(np.diff(weights, axis=1) <= 1e-12)
    assert np.allclose(weights.sum(axis=1), 1)


def test_ordered_simplex_custom_order():
    weights = ordered_simplex(3, num_samples=300, order=np.array([2, 0, 1]), seed=1)
    assert np.all(weights[:, 2] >= weights[:, 0])
    assert np.all(weights[:, 0] >= weights[:, 1])


def test_ordered_simplex_matches_rank_order_centroid():
    # the mean of the ordered simplex is the rank order centroid weight vector
    weights = ordered_simplex(3, num_samples=100000, seed=2)
    roc = np.array([sum(1 / i for i in range(r, 4)) / 3 for r in range(1, 4)])
    assert np.allclose(weights.mean(axis=0), roc, atol=0.005)


def test_ordered_simplex_incomplete_order_error():
    with raises(ValueError):
        ordered_simplex(3, num_samples=10, order=np.array([0, 1]))


def test_ordered_simplex_out_of_range_order_error():
    with raises(IndexError):
        ordered_simplex(3, num_samples=10, order=np.array([0, 1, 5]))
