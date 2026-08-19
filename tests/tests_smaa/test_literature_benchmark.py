# Copyright (c) 2026 Bartosz Paradowski

"""Regression against the published SMAA results.

Both founding papers report full input data and full results, which makes them the strongest
available check: an implementation error would have to reproduce someone else's numbers by
accident. Values in the papers are rounded to whole percentages, so the tolerance is set
accordingly.
"""

import numpy as np
import pytest

from pysensmcda.sampling import uniform_matrix
from pysensmcda.smaa import smaa2

pytestmark = pytest.mark.slow

SAMPLES = 100000


def linear_value_function(base_matrix, types):
    """Additive utility with partial value functions scaling worst..best to [0, 1]."""
    oriented = base_matrix * types
    worst, best = oriented.min(axis=0), oriented.max(axis=0)
    span = np.where(best - worst == 0, 1.0, best - worst)

    def method(matrix, weights, criteria_types):
        return ((matrix * criteria_types - worst) / span) @ weights

    return method


@pytest.fixture(scope="module")
def municipal_plan():
    """Lahdelma, Hokkanen, Salminen (1998), EJOR 106(1), section 5. Six alternatives, four criteria."""
    matrix = np.array(
        [
            [5.0, -1.5, 15.0, 4.0],
            [2.5, -3.8, 25.0, 2.5],
            [3.0, -2.8, 10.0, 2.8],
            [3.0, -3.2, 16.0, 3.2],
            [2.0, -6.7, 0.0, 1.0],
            [4.0, -3.4, 30.0, 3.5],
        ]
    )
    types = np.ones(4)
    samples = uniform_matrix(
        matrix,
        absolute=np.array([0.5, np.nan, 10.0, 0.5]),
        relative=np.array([np.nan, 0.10, np.nan, np.nan]),
        num_samples=SAMPLES,
        seed=1998,
    )
    return smaa2(
        linear_value_function(matrix, types), matrix, types, num_samples=SAMPLES, matrix_samples=samples, seed=1998
    )


@pytest.fixture(scope="module")
def helsinki_harbour():
    """Lahdelma, Salminen (2001), Operations Research 49(3), section 5. Thirteen alternatives."""
    matrix = np.array(
        [
            [4, 1.0, 985, 30, 166, 705, 25000, 4.5, 4.2, 15.1, 1.75],
            [4, 2.5, 985, 30, 166, 765, 25000, 4.5, 4.1, 15.3, 1.69],
            [4, 1.5, 985, 30, 166, 705, 25000, 4.5, 4.3, 12.7, 1.75],
            [4, 1.5, 985, 30, 166, 705, 25000, 4.5, 4.3, 12.2, 1.65],
            [4, 1.5, 985, 35, 177, 705, 25000, 4.5, 4.4, 15.1, 1.68],
            [4, 2.5, 985, 35, 177, 765, 25000, 4.5, 4.3, 15.3, 1.62],
            [4, 2.0, 985, 35, 177, 705, 25000, 4.5, 4.5, 12.7, 1.68],
            [4, 2.0, 985, 35, 177, 705, 25000, 4.5, 4.5, 12.2, 1.58],
            [4, 1.0, 985, 35, 166, 705, 25000, 4.5, 4.6, 14.8, 1.72],
            [4, 2.5, 985, 35, 166, 765, 25000, 4.5, 4.5, 15.0, 1.66],
            [4, 1.5, 985, 35, 166, 705, 25000, 4.5, 4.7, 12.4, 1.72],
            [4, 2.0, 985, 35, 166, 705, 25000, 4.5, 4.7, 11.9, 1.62],
            [1, 0.0, 1300, 50, 266, 4200, 0, 2.0, 1.0, 18.8, 1.00],
        ]
    )
    types = np.array([-1, -1, -1, 1, 1, -1, 1, 1, 1, -1, 1])
    delta = (matrix.max(axis=0) - matrix.min(axis=0)) / 10
    samples = uniform_matrix(matrix, absolute=delta, num_samples=SAMPLES, seed=2001)
    return smaa2(
        linear_value_function(matrix, types), matrix, types, num_samples=SAMPLES, matrix_samples=samples, seed=2001
    )


def test_municipal_plan_acceptability_indices(municipal_plan):
    published = np.array([74, 1, 0, 0, 0, 25])
    assert np.allclose(municipal_plan.acceptability * 100, published, atol=1.0)


def test_municipal_plan_confidence_factors(municipal_plan):
    published = np.array([99, 12, 0, 1, np.nan, 71])
    computed = municipal_plan.confidence_factors * 100
    comparable = ~np.isnan(published) & ~np.isnan(computed)
    assert np.allclose(computed[comparable], published[comparable], atol=2.0)


def test_municipal_plan_near_zero_acceptability_is_reported_as_undefined(municipal_plan):
    # Alternative III is convex dominated: its favourable weight set is non-empty but has
    # negligible volume, so simulation never samples it and the central weight vector - and with
    # it the confidence factor - comes back undefined rather than as the paper's rounded zero.
    # Nothing here is wrong; it is the limit of a sampling route, and exactly what the exact
    # linear programming route in pysensmcda.smaa.exact_acceptability exists to resolve.
    assert np.isclose(municipal_plan.acceptability[2], 0, atol=0.005)
    assert np.isnan(municipal_plan.confidence_factors[2])


def test_municipal_plan_dominated_alternative_has_no_central_weights(municipal_plan):
    # alternative V is convex dominated, so the paper reports no central weight vector for it
    assert np.isnan(municipal_plan.central_weights[4]).all()


def test_helsinki_acceptability_indices(helsinki_harbour):
    published = np.array([5, 0, 5, 3, 4, 0, 9, 8, 18, 0, 27, 11, 10])
    assert np.allclose(helsinki_harbour.acceptability * 100, published, atol=1.0)


def test_helsinki_rank_acceptability_matrix(helsinki_harbour):
    published = np.array(
        [
            [5, 7, 7, 7, 7, 7, 9, 11, 13, 11, 10, 6, 1],
            [0, 0, 0, 0, 0, 1, 1, 2, 4, 9, 19, 47, 16],
            [5, 8, 9, 11, 12, 13, 11, 9, 8, 7, 5, 2, 1],
            [3, 6, 8, 10, 11, 12, 11, 10, 10, 8, 6, 4, 1],
            [4, 7, 9, 10, 11, 11, 12, 13, 12, 6, 3, 1, 0],
            [0, 1, 1, 2, 3, 4, 5, 7, 10, 19, 26, 19, 2],
            [9, 12, 13, 13, 13, 12, 10, 8, 6, 3, 1, 0, 0],
            [8, 10, 11, 11, 11, 11, 10, 10, 9, 5, 2, 1, 0],
            [18, 15, 11, 10, 9, 9, 11, 8, 5, 3, 1, 1, 0],
            [0, 1, 1, 2, 3, 4, 6, 9, 12, 22, 22, 15, 3],
            [27, 21, 16, 12, 9, 6, 4, 2, 1, 1, 0, 0, 0],
            [11, 12, 12, 11, 10, 10, 9, 9, 8, 5, 2, 1, 0],
            [10, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 76],
        ]
    )
    assert np.allclose(helsinki_harbour.rank_acceptability * 100, published, atol=1.0)


def test_helsinki_holistic_acceptability_with_centroid_metaweights(helsinki_harbour):
    # this is what pins the metaweight definition: the normalisation is alpha^1 = 1, and using
    # rank order centroid weights in their sum-to-one form would be off by a factor of ~3.18
    published = np.array([28, 7, 34, 30, 33, 14, 42, 39, 49, 14, 61, 42, 15])
    assert np.allclose(helsinki_harbour.holistic_acceptability * 100, published, atol=1.0)


def test_helsinki_kbr_acceptabilities(helsinki_harbour):
    published = np.array(
        [
            [5, 11, 18],
            [0, 0, 0],
            [5, 12, 22],
            [3, 9, 17],
            [4, 11, 20],
            [0, 1, 2],
            [9, 21, 34],
            [8, 18, 29],
            [18, 33, 45],
            [0, 1, 2],
            [27, 48, 64],
            [11, 22, 34],
            [10, 11, 12],
        ]
    )
    assert np.allclose(helsinki_harbour.kbr_acceptability[:, :3] * 100, published, atol=1.5)


def test_helsinki_extreme_alternative_is_best_or_worst(helsinki_harbour):
    # the ZERO alternative has a full confidence factor yet a modest acceptability, and takes
    # the last position most of the time - the pattern the holistic index was introduced for
    zero = helsinki_harbour.rank_acceptability[12]
    assert zero[-1] > 0.7
    assert np.isclose(helsinki_harbour.confidence_factors[12], 1.0, atol=0.02)
