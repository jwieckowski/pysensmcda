# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.robustness import pairwise_winning_indices


def test_pairwise_winning_indices_shape_and_diagonal(rankings):
    indices = pairwise_winning_indices(rankings)
    assert indices.shape == (4, 4)
    assert np.allclose(np.diag(indices), 0)


def test_pairwise_winning_indices_are_complementary(rankings):
    indices = pairwise_winning_indices(rankings)
    assert np.allclose(indices + indices.T + np.eye(4), 1)


def test_pairwise_winning_indices_match_the_definition():
    values = np.array([[1, 2, 3], [2, 1, 3], [1, 3, 2]])
    expected = np.array([[0, 2 / 3, 1], [1 / 3, 0, 2 / 3], [0, 1 / 3, 0]])
    assert np.allclose(pairwise_winning_indices(values), expected)


def test_pairwise_winning_indices_dominance_is_certain():
    values = np.tile([1, 2, 3], (10, 1))
    indices = pairwise_winning_indices(values)
    assert np.isclose(indices[0, 1], 1.0)
    assert np.isclose(indices[1, 0], 0.0)


def test_pairwise_winning_indices_ties_count_for_neither_side():
    values = np.array([[1, 1, 3], [1, 1, 3]])
    indices = pairwise_winning_indices(values)
    assert np.isclose(indices[0, 1], 0.0)
    assert np.isclose(indices[1, 0], 0.0)
    assert indices[0, 1] + indices[1, 0] < 1


def test_pairwise_winning_indices_induce_a_condorcet_order(rankings):
    indices = pairwise_winning_indices(rankings)
    wins = (indices > 0.5).sum(axis=1)
    assert wins[0] == 3  # the alternative always ranked first beats every other


def test_pairwise_winning_indices_works_on_simulation_output(simulation):
    indices = pairwise_winning_indices(simulation.rankings)
    assert np.allclose(indices + indices.T + np.eye(6), 1)


def test_pairwise_winning_indices_three_dimensional_error():
    with raises(ValueError):
        pairwise_winning_indices(np.zeros((2, 2, 2)))
