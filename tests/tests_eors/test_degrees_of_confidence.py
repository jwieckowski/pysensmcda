# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.eors import degrees_of_confidence, kde_modes


def test_degrees_of_confidence_are_bounded(eors_results):
    single, cross, aggregate = degrees_of_confidence(eors_results.preferences, eors_results.modes)
    for values in (single, cross, aggregate):
        assert values.shape == (6,)
        assert np.all((values >= 0) & (values <= 1))


def test_degrees_of_confidence_alpha_selects_the_perspective(eors_results):
    single, cross, _ = degrees_of_confidence(eors_results.preferences, eors_results.modes)
    assert np.allclose(degrees_of_confidence(eors_results.preferences, eors_results.modes, alpha=1.0)[2], single)
    assert np.allclose(degrees_of_confidence(eors_results.preferences, eors_results.modes, alpha=0.0)[2], cross)


def test_degrees_of_confidence_aggregate_is_a_convex_combination(eors_results):
    single, cross, aggregate = degrees_of_confidence(eors_results.preferences, eors_results.modes, alpha=0.3)
    assert np.allclose(aggregate, 0.3 * single + 0.7 * cross)


def test_degrees_of_confidence_wider_band_captures_more(eors_results):
    narrow = degrees_of_confidence(eors_results.preferences, eors_results.modes, cri=0.05)[0]
    wide = degrees_of_confidence(eors_results.preferences, eors_results.modes, cri=0.3)[0]
    assert np.all(wide >= narrow - 1e-12)


def test_degrees_of_confidence_saturates_when_the_band_exceeds_the_spread():
    # an alternative whose preference barely varies cannot be graded any further
    preferences = np.column_stack([np.linspace(0.49, 0.51, 500), np.linspace(0.0, 1.0, 500)])
    modes, _ = kde_modes(preferences)
    single, _, _ = degrees_of_confidence(preferences, modes, cri=0.1)
    assert np.isclose(single[0], 1.0)
    assert single[1] < 0.5


def test_degrees_of_confidence_cross_favours_an_isolated_alternative():
    # one alternative sits alone in its band, the other two overlap
    rng = np.random.default_rng(0)
    preferences = np.column_stack(
        [rng.normal(0.9, 0.01, 2000), rng.normal(0.3, 0.01, 2000), rng.normal(0.3, 0.01, 2000)]
    )
    modes, _ = kde_modes(preferences)
    _, cross, _ = degrees_of_confidence(preferences, modes, cri=0.1)
    assert cross[0] > cross[1]
    assert np.isclose(cross[0], 1.0, atol=0.05)


def test_degrees_of_confidence_mismatched_modes_error(eors_results):
    with raises(ValueError):
        degrees_of_confidence(eors_results.preferences, np.zeros(3))


def test_degrees_of_confidence_invalid_alpha_error(eors_results):
    with raises(ValueError):
        degrees_of_confidence(eors_results.preferences, eors_results.modes, alpha=1.5)
