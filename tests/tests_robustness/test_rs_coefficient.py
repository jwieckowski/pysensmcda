# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.robustness import rs_coefficient


def test_rs_coefficient_shape_and_range(rankings):
    values = rs_coefficient(rankings)
    assert values.shape == (4,)
    assert np.all((values >= 0) & (values <= 1))


def test_rs_coefficient_is_one_for_an_immovable_alternative(rankings):
    # the first and last columns never change position
    assert np.isclose(rs_coefficient(rankings)[0], 1.0)
    assert np.isclose(rs_coefficient(rankings)[3], 1.0)


def test_rs_coefficient_is_zero_for_the_widest_possible_span():
    values = rs_coefficient(np.array([[1, 2, 3], [3, 2, 1]]))
    assert np.isclose(values[0], 0.0)
    assert np.isclose(values[1], 1.0)


def test_rs_coefficient_matches_the_definition():
    # (N - 1 - span) / (N - 1) with N = 3 and spans of 1, 2, 1
    assert np.allclose(rs_coefficient(np.array([[1, 2, 3], [1, 3, 2], [2, 1, 3]])), [0.5, 0.0, 0.5])


def test_rs_coefficient_uses_only_the_extremes():
    # a single excursion to the bottom counts as much as a permanent one, which is the point
    occasional = np.vstack([np.tile([2, 1, 3], (99, 1)), [[3, 1, 2]]])
    frequent = np.vstack([np.tile([2, 1, 3], (50, 1)), np.tile([3, 1, 2], (50, 1))])
    assert np.allclose(rs_coefficient(occasional), rs_coefficient(frequent))


def test_rs_coefficient_explicit_problem_size():
    # rankings covering a subset of a larger problem would otherwise be scored too generously
    subset = np.array([[1, 2], [2, 1]])
    assert np.all(rs_coefficient(subset, n_alternatives=6) > rs_coefficient(subset))
    assert np.allclose(rs_coefficient(subset, n_alternatives=6), 0.8)


def test_rs_coefficient_single_alternative_column():
    assert np.allclose(rs_coefficient(np.array([2, 3, 2]), n_alternatives=5), [0.75])


def test_rs_coefficient_works_on_simulation_output(simulation):
    assert rs_coefficient(simulation.rankings).shape == (6,)


def test_rs_coefficient_works_on_eors_output(eors_results):
    assert rs_coefficient(eors_results.rankings).shape == (6,)


def test_rs_coefficient_too_few_alternatives_error():
    with raises(ValueError):
        rs_coefficient(np.array([[1], [1]]))


def test_rs_coefficient_type_error():
    with raises(TypeError):
        rs_coefficient([[1, 2], [2, 1]])


def test_rs_coefficient_three_dimensional_error():
    with raises(ValueError):
        rs_coefficient(np.zeros((2, 2, 2)))
