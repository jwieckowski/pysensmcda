# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.robustness import entropy_choice, entropy_ranking


def test_entropy_ranking_is_zero_for_one_repeated_ordering():
    assert np.isclose(entropy_ranking(np.tile([1, 2, 3], (10, 1))), 0.0)


def test_entropy_ranking_matches_the_definition():
    values = np.array([[1, 2, 3], [2, 1, 3], [1, 2, 3], [1, 2, 3]])
    expected = -(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25))
    assert np.isclose(entropy_ranking(values), expected)


def test_entropy_ranking_sees_uncertainty_the_choice_entropy_misses(rankings):
    # the same alternative always wins, but the order below it is a coin flip
    assert np.isclose(entropy_choice(rankings), 0.0)
    assert np.isclose(entropy_ranking(rankings), 1.0)


def test_entropy_ranking_is_at_least_the_choice_entropy(simulation):
    # every distinct winner implies a distinct ordering, so the ranking space is never coarser
    assert entropy_ranking(simulation.rankings) >= entropy_choice(simulation.rankings) - 1e-12


def test_entropy_ranking_normalised_is_bounded(simulation):
    assert 0 <= entropy_ranking(simulation.rankings, normalise=True) <= 1


def test_entropy_ranking_reaches_the_maximum_over_all_orderings():
    from itertools import permutations

    values = np.array(list(permutations([1, 2, 3])))
    assert np.isclose(entropy_ranking(values, normalise=True), 1.0)


def test_entropy_ranking_invalid_p0_error(rankings):
    with raises(ValueError):
        entropy_ranking(rankings, p0=-0.1)
