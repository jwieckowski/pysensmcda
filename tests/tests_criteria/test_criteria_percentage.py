# Copyright (c) 2024 Jakub Więckowski

import numpy as np
from pytest import raises

from pysensmcda.criteria import percentage_modification


def test_percentage_modification_single_change():
    weights = np.array([0.3, 0.3, 0.4])
    percentage = 5
    results = percentage_modification(weights, percentage)
    print(results[0])
    assert results[0][0] == 0
    assert results[0][1] == -0.01
    assert isinstance(results[0][2], np.ndarray)
    assert np.isclose(np.sum(results[0][2]), 1.0)


def test_percentage_modification_specific_indexes_step():
    weights = np.array([0.3, 0.3, 0.4])
    percentages = np.array([5, 5, 5])
    indexes = np.array([[0, 1], 2], dtype="object")
    results = percentage_modification(weights, percentages, indexes=indexes)
    assert results[0][0] == (0, 1)
    assert results[0][1] == (-0.01, -0.01)
    assert isinstance(results[0][2], np.ndarray)
    assert np.isclose(np.sum(results[0][2]), 1.0)


def test_percentage_modification_specific_direction():
    weights = np.array([0.3, 0.3, 0.4])
    percentages = np.array([6, 4, 5])
    direction = np.array([-1, 1, -1])
    results = percentage_modification(weights, percentages, direction=direction)
    assert results[0][0] == 0
    assert results[0][1] == -0.01
    assert isinstance(results[0][2], np.ndarray)
    assert np.isclose(np.sum(results[0][2]), 1.0)


def test_percentage_modification_specific_indexes_individual_step():
    weights = np.array([0.3, 0.3, 0.4])
    percentages = np.array([6, 4, 8])
    indexes = np.array([0, 2])
    step = 2
    results = percentage_modification(weights, percentages, indexes=indexes, step=step)
    assert results[0][0] == 0
    assert results[0][1] == -0.02
    assert isinstance(results[0][2], np.ndarray)
    assert np.isclose(np.sum(results[0][2]), 1.0)


def test_percentage_modification_error():
    weights = 1
    percentages = np.array([6, 4, 8])
    indexes = np.array([0, 2])
    step = 2
    with raises(TypeError):
        percentage_modification(weights, percentages, indexes=indexes, step=step)


def test_percentage_modification_follows_triantaphyllou_sanchez():
    # Triantaphyllou and Sanchez (1997): only the modified weight changes,
    # the weights are renormalized afterwards, and a negative weight is not feasible
    weights = np.array([0.5, 0.3, 0.2])
    results = percentage_modification(weights, 50, direction=np.array([1, 1, 1]), indexes=np.array([0]))
    _, change, new_weights = results[-1]
    assert change == 0.5
    np.testing.assert_allclose(new_weights, np.array([0.75, 0.3, 0.2]) / 1.25)
    # ratios between the unmodified weights are kept
    np.testing.assert_allclose(new_weights[1] / new_weights[2], 1.5)


def test_percentage_modification_never_returns_negative_weights():
    weights = np.array([0.8, 0.1, 0.1])
    for direction in (None, np.array([1, 1, 1]), np.array([-1, -1, -1])):
        for _, _, new_weights in percentage_modification(weights, 150, direction=direction, step=10):
            assert np.all(new_weights >= 0)
            np.testing.assert_allclose(np.sum(new_weights), 1)
    # a decrease by more than 100% is not feasible
    results = percentage_modification(weights, 150, direction=np.array([-1, -1, -1]), indexes=np.array([0]), step=10)
    assert max(abs(r[1]) for r in results) == 1.0


def test_percentage_modification_group_uses_direction_of_each_criterion():
    weights = np.array([0.4, 0.4, 0.2])
    indexes = np.array([[0, 1], 2], dtype="object")
    results = percentage_modification(weights, 10, direction=np.array([1, -1, 1]), indexes=indexes)
    for crit_idx, change, new_weights in results:
        if crit_idx == (0, 1):
            assert change[0] > 0 and change[1] < 0
            assert new_weights[0] > new_weights[1]
