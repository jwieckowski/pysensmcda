# Copyright (c) 2024 Jakub Więckowski

import numpy as np
from pytest import raises

from pysensmcda.compromise import HQ_compromise


def test_HQ_compromise_default_parameters():
    rankings = np.array([[2, 2, 2], [3, 4, 5], [1, 1, 4], [4, 3, 1], [7, 5, 7], [8, 8, 8], [5, 6, 3], [6, 7, 6]])
    (consensus, trust), weights, ranking = HQ_compromise(rankings)
    assert np.round(consensus, 2) == 0.85  # consensus index
    assert np.round(trust, 2) == 0.95  # trust index
    assert np.array_equal(np.round(weights, 3), np.array([0.5, 0.495, 0.006]))  # weights of rankings
    assert np.array_equal(np.round(ranking), np.array([2.0, 4.0, 1.0, 3.0, 6.0, 8.0, 5.0, 6.0]))  # rankings


def test_HQ_compromise_set_tolerance():
    rankings = np.array([[2, 2, 2], [3, 4, 5], [1, 1, 4], [4, 3, 1], [7, 5, 7], [8, 8, 8], [5, 6, 3], [6, 7, 6]])
    (consensus, trust), weights, ranking = HQ_compromise(rankings, max_iters=100, tol=10e-6)
    assert np.round(consensus, 2) == 0.85  # consensus index
    assert np.round(trust, 2) == 0.95  # trust index
    assert np.array_equal(np.round(weights, 3), np.array([0.5, 0.495, 0.006]))  # weights of rankings
    assert np.array_equal(np.round(ranking), np.array([2.0, 4.0, 1.0, 3.0, 6.0, 8.0, 5.0, 6.0]))  # rankings


def test_HQ_compromise_invalid_rankings():
    # This will raise a TypeError in the function
    rankings = "invalid_ranking"

    with raises(TypeError):
        HQ_compromise(rankings)


def test_HQ_compromise_mohammadi_rezaei_2020():
    # Tables 4, 5 and 12 of Mohammadi and Rezaei (2020): rankings of TOPSIS, VIKOR
    # and PROMETHEE, weights of the methods, R*, consensus index and trust level.
    # The printed equations do not give these values: Eq. (13) divides by 2K^2
    # (K alternatives) and Table 1 gives the Welsch minimizer exp(-s^2 / sigma^2);
    # with them Table 5 gives the weights (0, 1, 0) and a consensus index of 0.57.
    # The tables follow from dividing by 2M^2 (M methods) and exp(-s^2 / (2 sigma^2)),
    # which is what HQ_compromise computes.
    table_5 = np.array([[6, 5, 5], [1, 1, 1], [7, 7, 6], [2, 2, 4], [3, 6, 7], [5, 4, 3], [4, 3, 2]])
    (consensus, trust), weights, r_star = HQ_compromise(table_5)
    np.testing.assert_allclose(weights, [0.0056, 0.9502, 0.0442], atol=5e-5)
    np.testing.assert_allclose(r_star, [5.00, 1.00, 6.95, 2.08, 6.02, 3.96, 2.96], atol=0.015)
    np.testing.assert_allclose([consensus, trust], [0.80, 0.98], atol=0.005)

    table_4 = np.array([[1, 1, 1], [2, 2, 2], [7, 6, 6], [3, 3, 4], [6, 7, 7], [4, 4, 3], [5, 5, 5]])
    (consensus, trust), weights, r_star = HQ_compromise(table_4)
    np.testing.assert_allclose(weights, [0, 1, 0], atol=5e-3)
    np.testing.assert_allclose(np.round(r_star), [1, 2, 6, 3, 7, 4, 5])
    # printed as 0.80; the computed value is 0.806
    np.testing.assert_allclose([consensus, trust], [0.80, 1.00], atol=0.01)

    table_12 = np.array([[2, 3, 3], [1, 1, 1], [3, 2, 2]])
    (consensus, trust), weights, r_star = HQ_compromise(table_12)
    np.testing.assert_allclose(weights, [0, 0.5, 0.5], atol=5e-3)
    np.testing.assert_allclose(np.round(r_star), [3, 1, 2])
    # printed as 0.77; the computed value is 0.776
    np.testing.assert_allclose([consensus, trust], [0.77, 1.00], atol=0.01)
