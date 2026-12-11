# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.robustness import bp_coefficient


def test_bp_coefficient_shape_and_range(rankings):
    values = bp_coefficient(rankings, np.array([1, 2, 3, 4]))
    assert values.shape == (4,)
    assert np.all(np.abs(values[~np.isnan(values)]) <= 1 + 1e-12)


def test_bp_coefficient_is_zero_at_the_median():
    values = np.array([[1, 2, 3], [2, 1, 3], [3, 2, 1]])
    assert np.allclose(bp_coefficient(values, np.median(values, axis=0)), 0)


def test_bp_coefficient_sign_marks_the_direction():
    values = np.array([[1, 3], [2, 2], [3, 1]])
    # a reference above the median means a worse position, hence a positive coefficient
    assert bp_coefficient(values, np.array([3, 2]))[0] > 0
    assert bp_coefficient(values, np.array([1, 2]))[0] < 0


def test_bp_coefficient_reaches_the_extremes():
    values = np.array([[1, 2, 3], [2, 1, 3], [3, 2, 1]])
    assert np.allclose(bp_coefficient(values, np.array([1, 2, 3])), [-1.0, 0.0, 0.0])


def test_bp_coefficient_undefined_for_an_immovable_matching_reference():
    values = np.array([[1, 2], [1, 2]])
    assert np.isnan(bp_coefficient(values, np.array([1, 2]))).all()


def test_bp_coefficient_reference_outside_the_range_is_clamped():
    values = np.array([[2, 2], [2, 2]])
    assert np.allclose(bp_coefficient(values, np.array([5, 1])), [1.0, -1.0])


def test_bp_coefficient_complements_stability():
    from pysensmcda.robustness import rs_coefficient

    # a narrow range with the reference at its edge and a wide range with it at the centre are
    # different situations, and the two coefficients separate them
    narrow_edge = np.array([[1, 1], [2, 4]])
    assert rs_coefficient(narrow_edge, n_alternatives=4)[0] > 0.5
    assert abs(bp_coefficient(narrow_edge, np.array([1, 2]))[0]) == 1.0


def test_bp_coefficient_works_on_eors_output(eors_results):
    assert bp_coefficient(eors_results.rankings, eors_results.ranking).shape == (6,)


def test_bp_coefficient_mismatched_reference_error(rankings):
    with raises(ValueError):
        bp_coefficient(rankings, np.array([1, 2]))


def test_bp_coefficient_type_error(rankings):
    with raises(TypeError):
        bp_coefficient(rankings, [1, 2, 3, 4])


def test_bp_coefficient_clips_reference_outside_range():
    # Eq. (5) of Paradowski et al. (2025) lies in [-1, 1] for a reference
    # position within the observed range; outside it the value is clipped,
    # as documented, instead of 3 and -2
    rankings = np.array([[1, 3], [2, 2], [3, 1]])
    np.testing.assert_allclose(bp_coefficient(rankings, np.array([5, 0])), [1.0, -1.0])
    np.testing.assert_allclose(bp_coefficient(rankings, np.array([3, 1])), [1.0, -1.0])
