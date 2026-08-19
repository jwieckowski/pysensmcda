# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.sampling import uniform_matrix


def test_uniform_matrix_shape():
    matrix = np.array([[5.0, -1.5], [2.5, -3.8]])
    samples = uniform_matrix(matrix, absolute=0.5, num_samples=100, seed=0)
    assert samples.shape == (100, 2, 2)


def test_uniform_matrix_absolute_tolerance_bounds():
    matrix = np.array([[5.0, 10.0]])
    samples = uniform_matrix(matrix, absolute=np.array([0.5, 2.0]), num_samples=5000, seed=0)
    assert samples[:, 0, 0].min() >= 4.5 - 1e-9
    assert samples[:, 0, 0].max() <= 5.5 + 1e-9
    assert samples[:, 0, 1].min() >= 8.0 - 1e-9
    assert samples[:, 0, 1].max() <= 12.0 + 1e-9


def test_uniform_matrix_relative_tolerance_bounds():
    matrix = np.array([[10.0, -20.0]])
    samples = uniform_matrix(matrix, relative=0.1, num_samples=5000, seed=0)
    assert samples[:, 0, 0].min() >= 9.0 - 1e-9
    assert samples[:, 0, 1].min() >= -22.0 - 1e-9  # relative tolerance uses |value|


def test_uniform_matrix_mixed_tolerances():
    # the founding SMAA example mixes absolute and relative accuracy across criteria
    matrix = np.array([[5.0, -1.5]])
    samples = uniform_matrix(
        matrix,
        absolute=np.array([0.5, np.nan]),
        relative=np.array([np.nan, 0.1]),
        num_samples=5000,
        seed=0,
    )
    assert np.isclose(samples[:, 0, 0].max(), 5.5, atol=0.01)
    assert np.isclose(samples[:, 0, 1].min(), -1.65, atol=0.01)


def test_uniform_matrix_centred_on_nominal_values():
    matrix = np.array([[5.0, 10.0]])
    samples = uniform_matrix(matrix, absolute=1.0, num_samples=50000, seed=0)
    assert np.allclose(samples.mean(axis=0), matrix, atol=0.02)


def test_uniform_matrix_no_tolerance_error():
    with raises(ValueError):
        uniform_matrix(np.array([[1.0]]), num_samples=10)
