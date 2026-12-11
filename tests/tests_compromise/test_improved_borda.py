# Copyright (c) 2024 Jakub Więckowski

import numpy as np
from pymcdm.methods import TOPSIS, VIKOR
from pytest import raises

from pysensmcda.compromise import improved_borda


def test_improved_borda():
    topsis = TOPSIS()
    vikor = VIKOR()
    matrix = np.array([[4, 1, 6], [2, 6, 3], [9, 5, 7]])
    criteria_num = matrix.shape[1]
    weights = np.ones(criteria_num) / criteria_num
    types = np.ones(criteria_num)
    preferences = np.array([topsis(matrix, weights, types), vikor(matrix, weights, types)]).T

    compromise_ranking = improved_borda(preferences, [1, -1])

    assert np.array_equal(compromise_ranking, np.array([2, 3, 1]))


def test_improved_borda_invalid_rankings():
    # This will raise a TypeError in the function
    preferences = "wrong type"

    with raises(TypeError):
        improved_borda(preferences, [1, -1])


def test_improved_borda_wu_et_al_2018():
    # Wu et al. (2018), Section VI.B: utility values D(u) of the three MULTIMOORA
    # models (the second one is a cost model), Eq. (29) and (30) give
    # IBS = (0.4299, 0.0643, -0.0693, 0.099) and the ranking (1, 3, 4, 2)
    utilities = np.array([[0.555, 0.18, 0.129], [0.484, 0.29, 0.124], [0.388, 0.22, 0.081], [0.456, 0.19, 0.096]])
    for types in ([1, -1, 1], np.array([1, -1, 1])):
        np.testing.assert_array_equal(improved_borda(utilities, preference_types=types), [1, 3, 4, 2])
    np.testing.assert_array_equal(
        improved_borda(utilities, preference_types=np.array([1, -1, 1]), norm_types=np.array([1, 1, 1])), [1, 3, 4, 2]
    )
