# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.sampling import local_neighborhood, project_to_simplex


def test_local_neighborhood_shape_and_normalisation():
    weights = local_neighborhood(np.array([0.4, 0.3, 0.3]), num_samples=300, seed=0)
    assert weights.shape == (300, 3)
    assert np.allclose(weights.sum(axis=1), 1)


def test_local_neighborhood_ball_respects_radius():
    centre = np.array([0.4, 0.3, 0.2, 0.1])
    weights = local_neighborhood(centre, epsilon=0.02, num_samples=1000, distribution="ball", seed=0)
    assert np.linalg.norm(weights - centre, axis=1).max() <= 0.02 + 1e-9


def test_local_neighborhood_is_centred_on_the_reference():
    centre = np.array([0.4, 0.3, 0.2, 0.1])
    weights = local_neighborhood(centre, epsilon=0.02, num_samples=20000, seed=0)
    assert np.allclose(weights.mean(axis=0), centre, atol=0.002)


def test_local_neighborhood_common_random_numbers():
    # the same seed applied around two centres must produce the same offsets, so that the
    # sampling noise cancels when the two neighbourhoods are differenced
    centre = np.array([0.4, 0.3, 0.3])
    shifted = project_to_simplex(centre + np.array([0.02, 0.0, 0.0]))
    first = local_neighborhood(centre, seed=5) - centre
    second = local_neighborhood(shifted, seed=5) - shifted
    assert np.allclose(first, second, atol=1e-9)


def test_local_neighborhood_normal_distribution():
    weights = local_neighborhood(np.array([0.4, 0.3, 0.3]), num_samples=500, distribution="normal", seed=0)
    assert np.allclose(weights.sum(axis=1), 1)


def test_local_neighborhood_epsilon_controls_spread():
    centre = np.array([0.4, 0.3, 0.3])
    narrow = local_neighborhood(centre, epsilon=0.01, num_samples=2000, seed=0)
    wide = local_neighborhood(centre, epsilon=0.10, num_samples=2000, seed=0)
    assert narrow.std() < wide.std()


def test_local_neighborhood_invalid_distribution_error():
    with raises(ValueError):
        local_neighborhood(np.array([0.5, 0.5]), distribution="uniform")
