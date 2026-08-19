# Copyright (c) 2026 Bartosz Paradowski

"""Degenerate favourable weight sets, where the exact route says something simulation cannot.

An alternative can be preferred only on a lower-dimensional slice of the weight space: the slice
has zero volume, so its acceptability is genuinely zero, yet it is non-empty and has a
well-defined centre of gravity. Random sampling never lands on such a set no matter how many
iterations are run, which is the situation behind the alternatives reported in the founding SMAA
paper with a zero acceptability index and a printed central weight vector.
"""

import numpy as np

from pysensmcda.smaa import exact_acceptability, simulate

# the third alternative is best exactly where w1 = w2, a plane inside the three-criteria simplex
KNIFE_EDGE = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]])


def test_lower_dimensional_polytope_has_zero_volume():
    results = exact_acceptability(KNIFE_EDGE, np.ones(3), scaling="none", weight_bounds=False)
    assert np.isclose(results.acceptability[2], 0.0)
    assert np.allclose(results.acceptability[:2], 0.5)


def test_lower_dimensional_polytope_is_still_efficient():
    # zero acceptability is not domination: the alternative can be made best, just not robustly
    results = exact_acceptability(KNIFE_EDGE, np.ones(3), scaling="none", weight_bounds=False)
    assert results.efficient[2]
    assert results.polytope_dimension[2] == 1  # a line inside a two-dimensional simplex


def test_lower_dimensional_polytope_keeps_a_central_weight_vector():
    results = exact_acceptability(KNIFE_EDGE, np.ones(3), scaling="none", weight_bounds=False)
    centre = results.central_weights[2]
    assert not np.isnan(centre).any()
    assert np.isclose(centre.sum(), 1)
    assert np.isclose(centre[0], centre[1])  # it must lie on the w1 = w2 plane


def test_simulation_cannot_reach_a_zero_volume_region():
    # the contrast that motivates the exact route: no number of iterations finds this alternative
    estimated = simulate(
        lambda matrix, weights, types: matrix @ weights, KNIFE_EDGE, np.ones(3), num_samples=200000, seed=0
    ).rank_acceptability()[:, 0]
    assert estimated[2] == 0.0
    assert np.allclose(estimated[:2], 0.5, atol=0.01)


def test_two_criteria_polytopes_are_intervals():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.4]])
    results = exact_acceptability(matrix, np.ones(2), scaling="none")
    assert np.allclose(results.acceptability, [0.5, 0.5, 0.0])
    assert results.polytope_dimension[2] == 0  # a single point on the one-dimensional simplex


def test_two_criteria_weight_bounds_collapse_on_a_point():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.4]])
    results = exact_acceptability(matrix, np.ones(2), scaling="none")
    # coinciding bounds are the cheap signal that the favourable set has zero volume
    assert np.allclose(results.weight_min[2], results.weight_max[2])
    assert not np.allclose(results.weight_min[0], results.weight_max[0])
