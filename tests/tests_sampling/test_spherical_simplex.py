# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.sampling import spherical_simplex


def test_spherical_simplex_unit_norm():
    weights = spherical_simplex(4, num_samples=500, normalise=False, seed=0)
    assert np.allclose((weights**2).sum(axis=1), 1)
    assert np.all(weights >= 0)


def test_spherical_simplex_normalised_sums_to_one():
    weights = spherical_simplex(4, num_samples=500, normalise=True, seed=0)
    assert np.allclose(weights.sum(axis=1), 1)


def test_spherical_simplex_differs_from_linear():
    # a uniform distribution on the sphere is not uniform on the linear simplex
    from pysensmcda.sampling import uniform_simplex

    spherical = spherical_simplex(3, num_samples=50000, seed=0)
    linear = uniform_simplex(3, num_samples=50000, seed=0)
    assert spherical.std() < linear.std()


def test_spherical_simplex_type_error():
    with raises(TypeError):
        spherical_simplex(3, num_samples=10, normalise="yes")
