# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.sampling import ordinal_values


def test_ordinal_values_shape_and_range():
    values = ordinal_values(np.array([1, 2, 3]), num_samples=200, seed=0)
    assert values.shape == (200, 3)
    assert np.all((values >= 0) & (values <= 1))


def test_ordinal_values_respect_the_stated_order():
    values = ordinal_values(np.array([2, 1, 3]), num_samples=500, seed=0)
    assert np.all(values[:, 1] >= values[:, 0])  # rank 1 is best, so it gets the highest value
    assert np.all(values[:, 0] >= values[:, 2])


def test_ordinal_values_ties_share_a_value():
    values = ordinal_values(np.array([1, 3, 2, 1]), num_samples=200, seed=0)
    assert np.all(values[:, 0] == values[:, 3])


def test_ordinal_values_custom_bounds():
    values = ordinal_values(np.array([1, 2]), num_samples=500, bounds=(2.0, 5.0), seed=0)
    assert values.min() >= 2.0
    assert values.max() <= 5.0


def test_ordinal_values_all_tied():
    values = ordinal_values(np.array([1, 1, 1]), num_samples=10, seed=0)
    assert np.all(values == 0.5)


def test_ordinal_values_no_spacing_assumption():
    # gaps between consecutive levels vary across samples rather than being fixed
    values = ordinal_values(np.array([1, 2, 3]), num_samples=2000, seed=0)
    gaps = values[:, 0] - values[:, 1]
    assert gaps.std() > 0.05


def test_ordinal_values_two_dimensional_error():
    with raises(ValueError):
        ordinal_values(np.array([[1, 2], [2, 1]]), num_samples=10)


def test_ordinal_values_invalid_bounds_error():
    with raises(ValueError):
        ordinal_values(np.array([1, 2]), num_samples=10, bounds=(1.0, 0.0))
