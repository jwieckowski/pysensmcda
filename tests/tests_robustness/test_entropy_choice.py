# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.robustness import entropy_choice


def test_entropy_choice_is_zero_when_the_winner_never_changes(rankings):
    assert np.isclose(entropy_choice(rankings), 0.0)
    assert not np.signbit(entropy_choice(rankings))  # 0.0, not -0.0


def test_entropy_choice_is_maximal_for_an_even_split():
    values = np.array([[1, 2], [2, 1]])
    assert np.isclose(entropy_choice(values), 1.0)
    assert np.isclose(entropy_choice(values, normalise=True), 1.0)


def test_entropy_choice_matches_the_definition():
    values = np.array([[1, 2, 3], [2, 1, 3], [1, 3, 2], [1, 2, 3]])
    expected = -(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25))
    assert np.isclose(entropy_choice(values), expected)


def test_entropy_choice_normalised_is_bounded(simulation):
    value = entropy_choice(simulation.rankings, normalise=True)
    assert 0 <= value <= 1


def test_entropy_choice_ignores_positions_below_the_first(rankings):
    # the ordering under the winner flips between rankings, yet the choice entropy is zero
    assert np.isclose(entropy_choice(rankings), 0.0)
    assert len(np.unique(rankings, axis=0)) > 1


def test_entropy_choice_baseline_probability_scales_the_result():
    values = np.array([[1, 2], [2, 1]])
    # H(p0) = -p0 log2 p0 + p0 H, which happens to equal H at p0 = 0.5 for an even split
    assert np.isclose(entropy_choice(values, p0=0.25), 0.75)
    assert not np.isclose(entropy_choice(values, p0=0.25), entropy_choice(values))


def test_entropy_choice_invalid_p0_error(rankings):
    with raises(ValueError):
        entropy_choice(rankings, p0=1.5)
