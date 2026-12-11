# Copyright (c) 2024 Jakub Więckowski

import numpy as np
from pymcdm.methods import ARAS
from pytest import raises

from pysensmcda.ranking import ranking_alteration


def test_ranking_alteration_default_parameters():
    weights = np.array([0.4, 0.5, 0.1])
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    types = np.array([-1, 1, -1])
    aras = ARAS()
    pref = aras(matrix, weights, types)
    initial_ranking = aras.rank(pref)
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    ranking_descending = True
    results = ranking_alteration(weights, initial_ranking, aras, call_kwargs, ranking_descending)
    assert len(results) == len(initial_ranking)
    assert isinstance(results[0], tuple)
    assert results[0][0] == 0
    assert isinstance(results[0][1], np.ndarray)
    assert isinstance(results[0][2], np.ndarray)


def test_ranking_alteration_custom_step():
    weights = np.array([0.4, 0.5, 0.1])
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    types = np.array([-1, 1, -1])
    aras = ARAS()
    pref = aras(matrix, weights, types)
    initial_ranking = aras.rank(pref)
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    ranking_descending = True
    step = 0.05
    results = ranking_alteration(weights, initial_ranking, aras, call_kwargs, ranking_descending, step)
    assert len(results) == len(initial_ranking)
    assert isinstance(results[0], tuple)
    assert results[0][0] == 0
    assert isinstance(results[0][1], np.ndarray)
    assert isinstance(results[0][2], np.ndarray)


def test_ranking_alteration_error():
    weights = np.array([0.4, 0.5, 0.1])
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    types = np.array([-1, 1, -1])
    aras = ARAS()
    pref = aras(matrix, weights, types)
    initial_ranking = aras.rank(pref)
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    ranking_descending = True
    step = 0.05
    with raises(TypeError):
        ranking_alteration(1, initial_ranking, aras, call_kwargs, ranking_descending, step)


def test_ranking_alteration_searches_both_directions():
    # Decreasing w1 reaches 0 before the ranking changes, increasing it by 0.3
    # changes the ranking; the search has to continue in the open direction
    # (Maliene et al., 2018, change the weights both up and down).
    from pymcdm.methods import TOPSIS

    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]], dtype=float)
    weights = np.array([0.05, 0.55, 0.4])
    types = np.array([-1, 1, -1])
    topsis = TOPSIS()
    initial_ranking = topsis.rank(topsis(matrix, weights, types))
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    results = ranking_alteration(weights, initial_ranking, topsis, call_kwargs, True)
    crit_idx, new_weights, new_ranking = results[0]
    assert crit_idx == 0
    assert not np.array_equal(new_ranking, initial_ranking)
    assert new_weights[0] > weights[0]
    np.testing.assert_allclose(np.sum(new_weights), 1)


def test_ranking_alteration_keeps_call_kwargs():
    weights = np.array([0.4, 0.5, 0.1])
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    types = np.array([-1, 1, -1])
    aras = ARAS()
    initial_ranking = aras.rank(aras(matrix, weights, types))
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    ranking_alteration(weights, initial_ranking, aras, call_kwargs, True)
    assert call_kwargs["weights"] is weights
