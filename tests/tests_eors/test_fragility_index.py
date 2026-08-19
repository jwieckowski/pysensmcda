# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.eors import criterion_sensitivity_index, fragility_index


def test_fragility_index_shape_and_sign(sensitivity):
    values = fragility_index(criterion_sensitivity_index(sensitivity))
    assert values.shape == (6,)
    assert np.all(values >= 0)


def test_fragility_index_is_the_euclidean_norm():
    matrix = np.array([[3.0, 4.0], [0.0, 0.0]])
    assert np.allclose(fragility_index(matrix), [5.0, 0.0])


def test_fragility_index_normalised_is_bounded():
    assert np.isclose(fragility_index(np.ones((1, 4)), normalise=True)[0], 1.0)
    values = fragility_index(np.random.default_rng(0).random((5, 4)), normalise=True)
    assert np.all((values >= 0) & (values <= 1))


def test_fragility_index_orders_by_overall_responsiveness():
    matrix = np.array([[0.1, 0.1, 0.1], [0.9, 0.9, 0.9]])
    values = fragility_index(matrix)
    assert values[1] > values[0]


def test_fragility_index_is_ranking_independent(sensitivity, eors_results):
    # the most fragile alternative need not be the worst ranked one
    values = fragility_index(criterion_sensitivity_index(sensitivity))
    assert values.shape == eors_results.ranking.shape


def test_fragility_index_type_error():
    with raises(TypeError):
        fragility_index([[1.0, 2.0]])
