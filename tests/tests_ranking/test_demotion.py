# Copyright (c) 2024 Jakub Więckowski

import numpy as np
from pymcdm.methods import COPRAS
from pytest import raises

from pysensmcda.ranking import ranking_demotion


def test_ranking_demotion_default_parameters():
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    weights = np.array([0.4, 0.5, 0.1])
    types = np.array([-1, 1, -1])
    copras = COPRAS()
    pref = copras(matrix, weights, types)
    initial_ranking = copras.rank(pref)
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    ranking_descending = True
    direction = np.array([1, -1, 1])
    step = 0.5
    max_modification = 100
    results = ranking_demotion(
        matrix,
        initial_ranking,
        copras,
        call_kwargs,
        ranking_descending,
        direction,
        step,
        max_modification=max_modification,
    )
    assert len(results) == 9
    assert len(results[0]) == 4
    assert isinstance(results[0][0], int)
    assert isinstance(results[0][1], int)
    assert isinstance(results[0][2], float)


def test_ranking_demotion_custom_bounds():
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    weights = np.array([0.4, 0.5, 0.1])
    types = np.array([-1, 1, -1])
    copras = COPRAS()
    initial_ranking = np.array([2, 3, 1])
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    ranking_descending = True
    direction = np.array([1, -1, 1])
    step = 0.5
    bounds = np.array([15, 0, 20])
    results = ranking_demotion(
        matrix, initial_ranking, copras, call_kwargs, ranking_descending, direction, step, bounds
    )
    assert len(results) == 9
    assert len(results[0]) == 4
    assert isinstance(results[0][0], int)
    assert isinstance(results[0][1], int)
    assert isinstance(results[0][2], float)


def test_ranking_demotion_custom_positions():
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    weights = np.array([0.4, 0.5, 0.1])
    types = np.array([-1, 1, -1])
    copras = COPRAS()
    initial_ranking = np.array([2, 3, 1])
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    ranking_descending = True
    direction = types * -1
    step = 0.5
    bounds = np.array([15, 0, 20])
    positions = np.array([3, 3, 1])
    results = ranking_demotion(
        matrix, initial_ranking, copras, call_kwargs, ranking_descending, direction, step, bounds, positions
    )
    assert len(results) == 9
    assert len(results[0]) == 4
    assert isinstance(results[0][0], int)
    assert isinstance(results[0][1], int)
    assert isinstance(results[0][2], float)


def _wsm(matrix, weights, types):
    # weighted sum of min-max normalized values; used instead of a pymcdm
    # method so that the expected values do not depend on the pymcdm version
    m = np.asarray(matrix, dtype=float)
    low, high = m.min(axis=0), m.max(axis=0)
    span = np.where(high > low, high - low, 1.0)
    normalized = np.where(types == 1, (m - low) / span, (high - m) / span)
    return normalized @ weights


_wsm.rank = lambda preferences: (-preferences).argsort().argsort() + 1.0


def test_ranking_demotion_without_zeros():
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    weights = np.array([0.4, 0.5, 0.1])
    types = np.array([-1, 1, -1])
    initial_ranking = _wsm.rank(_wsm(matrix, weights, types))
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    results = ranking_demotion(
        matrix,
        initial_ranking,
        _wsm,
        call_kwargs,
        True,
        types * -1,
        0.5,
        max_modification=100,
        return_zeros=False,
    )
    assert [r[:2] for r in results] == [[0, 0], [0, 1], [2, 0], [2, 1]]
    np.testing.assert_allclose([r[2] for r in results], [5.5, 1.0, 14.0, 2.5])
    assert [r[3] for r in results] == [3, 3, 2, 3]
    for alt_idx, crit_idx, change, position in results:
        new_matrix = matrix.astype(float)
        new_matrix[alt_idx, crit_idx] = change
        assert _wsm.rank(_wsm(new_matrix, weights, types))[alt_idx] == position
    assert call_kwargs["matrix"] is matrix


def test_ranking_demotion_error():
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    weights = np.array([0.4, 0.5, 0.1])
    types = np.array([-1, 1, -1])
    copras = COPRAS()
    initial_ranking = np.array([2, 3, 1])
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    ranking_descending = True
    direction = types * -1
    step = 0.5
    max_modification = 10
    return_zeros = False
    with raises(TypeError):
        ranking_demotion(
            1,
            initial_ranking,
            copras,
            call_kwargs,
            ranking_descending,
            direction,
            step,
            max_modification=max_modification,
            return_zeros=return_zeros,
        )
