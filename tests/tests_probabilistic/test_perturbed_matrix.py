# Copyright (c) 2024 Jakub Więckowski

import numpy as np
from pytest import raises

from pysensmcda.probabilistic import perturbed_matrix


def test_perturbed_matrix_default_parameters():
    matrix = np.array([[4, 3, 7], [1, 9, 6], [7, 5, 3]])
    simulations = 1000
    results = perturbed_matrix(matrix, simulations)
    assert len(results) == simulations
    assert all(np.array_equal(r.shape, matrix.shape) for r in results)


def test_perturbed_matrix_custom_parameters():
    matrix = np.array([[4, 3, 7], [1, 9, 6], [7, 5, 3]])
    simulations = 500
    precision = 3
    perturbation_scale = 1
    results = perturbed_matrix(matrix, simulations, precision, perturbation_scale)
    assert len(results) == simulations
    assert all(np.array_equal(r.shape, matrix.shape) for r in results)


def test_perturbed_matrix_column_scale():
    matrix = np.array([[4, 3, 7], [1, 9, 6], [7, 5, 3]])
    simulations = 100
    precision = 3
    perturbation_scale = np.array([0.5, 1, 0.4])
    results = perturbed_matrix(matrix, simulations, precision, perturbation_scale)
    assert len(results) == simulations
    assert all(np.array_equal(r.shape, matrix.shape) for r in results)


def test_perturbed_matrix_2d_scale():
    matrix = np.array([[4, 3, 7], [1, 9, 6], [7, 5, 3]])
    simulations = 100
    precision = 3
    perturbation_scale = np.array([[0.4, 0.5, 1], [0.7, 0.3, 1.2], [0.5, 0.1, 1.5]])
    results = perturbed_matrix(matrix, simulations, precision, perturbation_scale)
    assert len(results) == simulations
    assert all(np.array_equal(r.shape, matrix.shape) for r in results)


def test_perturbed_matrix_error():
    matrix = 1
    simulations = 100
    precision = 3
    perturbation_scale = np.array([[0.4, 0.5, 1], [0.7, 0.3, 1.2], [0.5, 0.1, 1.5]])
    with raises(TypeError):
        perturbed_matrix(matrix, simulations, precision, perturbation_scale)


def test_perturbed_matrix_scalar_scale_non_square_matrix():
    # a scalar scale was broadcast as one value per row, which failed for any
    # matrix with a different number of rows and columns
    matrix = np.arange(1, 13, dtype=float).reshape(4, 3)
    results = perturbed_matrix(matrix, 50, perturbation_scale=0.1)
    assert results.shape == (50, 4, 3)
    assert np.all(np.abs(results - matrix) <= 0.1 + 1e-9)
