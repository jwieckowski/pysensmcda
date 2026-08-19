# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.sampling import weight_constraints


def test_weight_constraints_no_information_is_empty():
    A, b = weight_constraints(3)
    assert A.shape == (0, 3)
    assert b.shape == (0,)


def test_weight_constraints_order_encodes_pairwise_inequalities():
    A, b = weight_constraints(3, order=[0, 1, 2])
    assert A.shape == (2, 3)
    # each row encodes w_worse - w_better <= 0, so a decreasing vector satisfies the system
    assert np.all(A @ np.array([0.5, 0.3, 0.2]) <= b + 1e-12)
    assert np.any(A @ np.array([0.2, 0.3, 0.5]) > b)


def test_weight_constraints_bounds():
    A, b = weight_constraints(3, bounds={0: (0.4, 0.6)})
    assert A.shape == (2, 3)
    assert np.all(A @ np.array([0.5, 0.25, 0.25]) <= b + 1e-12)
    assert np.any(A @ np.array([0.7, 0.15, 0.15]) > b)


def test_weight_constraints_one_sided_bound():
    A, _ = weight_constraints(3, bounds={1: (0.2, None)})
    assert A.shape == (1, 3)


def test_weight_constraints_tradeoff_reduces_to_linear():
    A, b = weight_constraints(3, tradeoffs={(0, 2): (2.0, None)})
    assert A.shape == (1, 3)
    assert np.all(A @ np.array([0.6, 0.2, 0.2]) <= b + 1e-12)  # w0 / w2 = 3 >= 2
    assert np.any(A @ np.array([0.2, 0.2, 0.6]) > b)  # w0 / w2 = 0.33 < 2


def test_weight_constraints_combined_stack():
    A, b = weight_constraints(3, order=[0, 1, 2], bounds={0: (0.2, None)}, tradeoffs={(0, 2): (2.0, None)})
    assert A.shape == (4, 3)
    assert b.shape == (4,)


def test_weight_constraints_explicit_linear_system():
    extra = (np.array([[1.0, -1.0, 0.0]]), np.array([0.0]))
    A, _ = weight_constraints(3, linear=extra)
    assert A.shape == (1, 3)


def test_weight_constraints_duplicate_order_error():
    with raises(ValueError):
        weight_constraints(3, order=[0, 0, 1])


def test_weight_constraints_mismatched_linear_error():
    with raises(ValueError):
        weight_constraints(3, linear=(np.eye(2), np.zeros(2)))


def test_weight_constraints_out_of_range_bound_error():
    with raises(IndexError):
        weight_constraints(3, bounds={7: (0.1, 0.9)})


def test_weight_constraints_out_of_range_tradeoff_error():
    with raises(IndexError):
        weight_constraints(3, tradeoffs={(0, 9): (2.0, None)})
