# Copyright (c) 2024 Jakub Więckowski

import numpy as np
from pytest import raises

from pysensmcda.alternative import percentage_modification


def test_percentage_modification_single_percentage():
    matrix = np.array([[4, 1, 6], [2, 6, 3], [9, 5, 7]])
    percentages = 5
    results = percentage_modification(matrix, percentages)
    assert results[0][0] == 0  # index of modified alternative
    assert results[0][1] == 0  # index of modified criterion
    assert results[0][2] == -0.01  # modified value
    assert isinstance(results[0][3], np.ndarray)  # modified matrix


def test_percentage_modification_percentage_list():
    matrix = np.array([[4, 1, 6], [2, 6, 3], [9, 5, 7]])
    percentages = np.array([3, 5, 8])
    results = percentage_modification(matrix, percentages)
    assert results[0][0] == 0  # index of modified alternative
    assert results[0][1] == 0  # index of modified criterion
    assert results[0][2] == -0.01  # modified value
    assert isinstance(results[0][3], np.ndarray)  # modified matrix


def test_percentage_modification_percentage_list_with_direction():
    matrix = np.array([[4, 1, 6], [2, 6, 3], [9, 5, 7]])
    percentages = np.array([2, 4, 6])
    direction = np.array([1, 1, -1])
    results = percentage_modification(matrix, percentages, direction)
    assert results[0][0] == 0  # index of modified alternative
    assert results[0][1] == 0  # index of modified criterion
    assert results[0][2] == 0.01  # modified value
    assert isinstance(results[0][3], np.ndarray)  # modified matrix


def test_percentage_modification_percentage_list_with_indexes():
    matrix = np.array([[4, 1, 6], [2, 6, 3], [9, 5, 7]])
    percentages = np.array([1, 4, 2])
    indexes = np.array([[0, 2], 1], dtype="object")
    results = percentage_modification(matrix, percentages, indexes=indexes)
    assert results[0][0] == 0  # index of modified alternative
    assert results[0][1] == (0, 2)  # index of modified criterion
    assert results[0][2] == (-0.01, -0.01)  # modified value
    assert isinstance(results[0][3], np.ndarray)  # modified matrix


def test_percentage_modification_percentage_list_with_step():
    matrix = np.array([[4, 1, 6], [2, 6, 3], [9, 5, 7]])
    percentages = np.array([2, 4, 9])
    step = np.array([2, 2, 3])
    results = percentage_modification(matrix, percentages, step=step)
    assert results[0][0] == 0  # index of modified alternative
    assert results[0][1] == 0  # index of modified criterion
    assert results[0][2] == -0.02  # modified value
    assert isinstance(results[0][3], np.ndarray)  # modified matrix


def test_percentage_modification_error():
    matrix = 1
    percentages = np.array([2, 4, 9])
    with raises(TypeError):
        percentage_modification(matrix, percentages)


def test_percentage_modification_group_uses_direction_of_each_criterion():
    matrix = np.array([[10.0, 10, 10], [20, 20, 20]])
    indexes = np.array([[0, 1], 2], dtype="object")
    results = percentage_modification(matrix, 10, direction=np.array([1, -1, 1]), indexes=indexes)
    group = [r for r in results if r[1] == (0, 1)]
    for alt_idx, _, change, new_matrix in group:
        assert change[0] > 0 and change[1] < 0
        np.testing.assert_allclose(new_matrix[alt_idx, :2], matrix[alt_idx, :2] * (1 + np.array(change)))
