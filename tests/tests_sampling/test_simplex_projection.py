# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.sampling import project_to_simplex


def test_project_to_simplex_single_vector():
    projected = project_to_simplex(np.array([0.5, 0.4, 0.4]))
    assert projected.shape == (3,)
    assert np.isclose(projected.sum(), 1)
    assert np.allclose(projected, [0.4, 0.3, 0.3])


def test_project_to_simplex_clips_negative_values():
    assert np.allclose(project_to_simplex(np.array([1.2, -0.3, 0.1])), [1.0, 0.0, 0.0])


def test_project_to_simplex_batch():
    points = np.random.default_rng(0).normal(0, 1, (200, 5))
    projected = project_to_simplex(points)
    assert projected.shape == (200, 5)
    assert np.allclose(projected.sum(axis=1), 1)
    assert np.all(projected >= -1e-12)


def test_project_to_simplex_is_idempotent():
    points = project_to_simplex(np.random.default_rng(1).normal(0, 1, (100, 4)))
    assert np.allclose(project_to_simplex(points), points)


def test_project_to_simplex_leaves_feasible_points_unchanged():
    weights = np.array([0.5, 0.3, 0.2])
    assert np.allclose(project_to_simplex(weights), weights)


def test_project_to_simplex_is_the_nearest_feasible_point():
    target = np.array([0.9, 0.4, -0.2])
    projected = project_to_simplex(target)
    candidates = np.random.default_rng(2).dirichlet(np.ones(3), size=5000)
    assert np.linalg.norm(projected - target) <= np.linalg.norm(candidates - target, axis=1).min() + 1e-9


def test_project_to_simplex_type_error():
    with raises(TypeError):
        project_to_simplex([0.5, 0.5])


def test_project_to_simplex_three_dimensional_error():
    with raises(ValueError):
        project_to_simplex(np.zeros((2, 2, 2)))
