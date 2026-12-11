# Copyright (c) 2024 Jakub Więckowski

import numpy as np
from pymcdm.methods import COPRAS
from pytest import raises

from pysensmcda.ranking import ranking_promotion


def test_ranking_promotion_default_parameters():
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    weights = np.array([0.4, 0.5, 0.1])
    types = np.array([-1, 1, -1])
    copras = COPRAS()
    pref = copras(matrix, weights, types)
    initial_ranking = copras.rank(pref)
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    ranking_descending = True
    direction = np.array([-1, 1, -1])
    step = 0.5
    max_modification = 1000
    results = ranking_promotion(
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


def test_ranking_promotion_custom_bounds():
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    weights = np.array([0.4, 0.5, 0.1])
    types = np.array([-1, 1, -1])
    copras = COPRAS()
    initial_ranking = np.array([2, 3, 1])
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    ranking_descending = True
    direction = np.array([-1, 1, -1])
    step = 0.5
    bounds = np.array([1, 15, 0])
    results = ranking_promotion(
        matrix, initial_ranking, copras, call_kwargs, ranking_descending, direction, step, bounds
    )
    assert len(results) == 9
    assert len(results[0]) == 4
    assert isinstance(results[0][0], int)
    assert isinstance(results[0][1], int)
    assert isinstance(results[0][2], float)


def test_ranking_promotion_custom_positions():
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    weights = np.array([0.4, 0.5, 0.1])
    types = np.array([-1, 1, -1])
    copras = COPRAS()
    initial_ranking = np.array([2, 3, 1])
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    ranking_descending = True
    direction = np.array([-1, 1, -1])
    step = 0.5
    bounds = np.array([1, 15, 0])
    positions = np.array([1, 2, 1])
    results = ranking_promotion(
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


def test_ranking_promotion_without_zeros():
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    weights = np.array([0.4, 0.5, 0.1])
    types = np.array([-1, 1, -1])
    initial_ranking = _wsm.rank(_wsm(matrix, weights, types))
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    results = ranking_promotion(
        matrix,
        initial_ranking,
        _wsm,
        call_kwargs,
        True,
        np.array([-1, 1, -1]),
        0.5,
        max_modification=1000,
        return_zeros=False,
    )
    # e.g. A2 with C2 raised from 3 to 4: scores (0.433, 0.51, 0.5), so A2 is first;
    # with C2 = 3.5 its score is 0.4475 and it stays behind A3
    assert [r[:2] for r in results] == [[0, 1], [0, 2], [1, 0], [1, 1]]
    np.testing.assert_allclose([r[2] for r in results], [3.5, 2.0, 5.5, 4.0])
    assert [r[3] for r in results] == [1, 1, 1, 1]


def _check_reported_positions(matrix, weights, types, method, results):
    # every reported change, put in the decision matrix, gives the reported position
    for alt_idx, crit_idx, change, position in results:
        new_matrix = matrix.astype(float)
        new_matrix[alt_idx, crit_idx] = change
        assert method.rank(method(new_matrix, weights, types))[alt_idx] == position


def test_ranking_promotion_integer_matrix_is_not_truncated():
    matrix = np.array([[4, 2, 6], [7, 3, 2], [9, 6, 8]])
    weights = np.array([0.4, 0.5, 0.1])
    types = np.array([-1, 1, -1])
    initial_ranking = _wsm.rank(_wsm(matrix, weights, types))
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    results = ranking_promotion(
        matrix,
        initial_ranking,
        _wsm,
        call_kwargs,
        True,
        np.array([-1, 1, -1]),
        0.5,
        max_modification=1000,
        return_zeros=False,
    )
    assert any(r[2] % 1 for r in results)
    _check_reported_positions(matrix, weights, types, _wsm, results)
    assert call_kwargs["matrix"] is matrix


def test_ranking_promotion_max_modification_is_a_percentage():
    matrix = np.array([[4.0, 2, 6], [7, 3, 2], [9, 6, 8]])
    weights = np.array([0.4, 0.5, 0.1])
    types = np.array([-1, 1, -1])
    tried = []

    def method(matrix, weights, types):
        tried.append(matrix.copy())
        return COPRAS()(matrix, weights, types)

    initial_ranking = COPRAS().rank(COPRAS()(matrix, weights, types))
    call_kwargs = {"matrix": matrix, "weights": weights, "types": types}
    ranking_promotion(
        matrix, initial_ranking, method, call_kwargs, True, np.array([-1, 1, -1]), 0.5, max_modification=50
    )
    changed = np.array([t - matrix for t in tried])
    # at most 50% of the initial value in the given direction, never below zero
    assert np.all(np.abs(changed) <= 0.5 * matrix + 1e-12)
    assert min(t.min() for t in tried) > 0


def test_ranking_promotion_error():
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
        ranking_promotion(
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
