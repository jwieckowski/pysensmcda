# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.sampling import dirichlet_weights


def test_dirichlet_weights_shape_and_normalisation():
    weights = dirichlet_weights(4, num_samples=500, seed=0)
    assert weights.shape == (500, 4)
    assert np.allclose(weights.sum(axis=1), 1)


def test_dirichlet_weights_concentration_controls_spread():
    tight = dirichlet_weights(3, num_samples=5000, concentration=100, seed=0)
    loose = dirichlet_weights(3, num_samples=5000, concentration=0.2, seed=0)
    assert tight.std() < loose.std()


def test_dirichlet_weights_vector_concentration_shifts_mean():
    weights = dirichlet_weights(3, num_samples=20000, concentration=np.array([8.0, 1.0, 1.0]), seed=0)
    assert weights.mean(axis=0)[0] > weights.mean(axis=0)[1]
    assert np.isclose(weights.mean(axis=0)[0], 0.8, atol=0.02)


def test_dirichlet_weights_negative_concentration_error():
    with raises(ValueError):
        dirichlet_weights(3, num_samples=10, concentration=-1.0)
