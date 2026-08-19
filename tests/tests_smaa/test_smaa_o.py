# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.smaa import smaa_o

MATRIX = np.array([[250.0, 8.0, 2.0], [310.0, 6.0, 1.0], [180.0, 9.0, 3.0]])
TYPES = np.array([-1, 1, 1])


def test_smaa_o_returns_valid_rank_acceptabilities():
    results = smaa_o(MATRIX, TYPES, ordinal_criteria=[2], num_samples=2000, seed=0)
    assert results.rank_acceptability.shape == (3, 3)
    assert np.allclose(results.rank_acceptability.sum(axis=1), 1)
    assert np.allclose(results.rank_acceptability.sum(axis=0), 1)


def test_smaa_o_confidence_factors_are_informative_without_cardinal_uncertainty():
    # ordinal criteria are themselves a source of uncertainty in the criteria space, so the
    # confidence factors carry information even though the cardinal values are exact
    results = smaa_o(MATRIX, TYPES, ordinal_criteria=[2], num_samples=2000, seed=0)
    defined = ~np.isnan(results.confidence_factors)
    assert not np.allclose(results.confidence_factors[defined], 1.0)


def test_smaa_o_respects_the_stated_ordinal_ranking():
    # the alternative ranked best on the ordinal criterion should not lose ground when that
    # criterion is given all the weight
    matrix = np.array([[1.0, 3.0], [1.0, 1.0], [1.0, 2.0]])
    results = smaa_o(matrix, np.array([1, 1]), ordinal_criteria=[1], num_samples=2000, seed=0)
    assert results.acceptability[1] >= results.acceptability[0]


def test_smaa_o_handles_ordinal_ties():
    matrix = np.array([[250.0, 8.0, 1.0], [310.0, 6.0, 1.0], [180.0, 9.0, 2.0]])
    results = smaa_o(matrix, TYPES, ordinal_criteria=[2], num_samples=1000, seed=0)
    assert np.allclose(results.rank_acceptability.sum(axis=1), 1)


def test_smaa_o_with_uncertain_cardinal_criteria():
    from pysensmcda.sampling import uniform_matrix

    samples = uniform_matrix(MATRIX, relative=0.05, num_samples=1000, seed=0)
    results = smaa_o(MATRIX, TYPES, ordinal_criteria=[2], num_samples=1000, matrix_samples=samples, seed=0)
    assert np.allclose(results.rank_acceptability.sum(axis=1), 1)


def test_smaa_o_is_reproducible():
    first = smaa_o(MATRIX, TYPES, ordinal_criteria=[2], num_samples=500, seed=3)
    second = smaa_o(MATRIX, TYPES, ordinal_criteria=[2], num_samples=500, seed=3)
    assert np.array_equal(first.rank_acceptability, second.rank_acceptability)


def test_smaa_o_no_ordinal_criteria_error():
    with raises(ValueError, match="smaa2"):
        smaa_o(MATRIX, TYPES, ordinal_criteria=[], num_samples=100)


def test_smaa_o_all_ordinal_criteria_error():
    with raises(ValueError, match="cardinal"):
        smaa_o(MATRIX, TYPES, ordinal_criteria=[0, 1, 2], num_samples=100)


def test_smaa_o_out_of_range_criterion_error():
    with raises(IndexError):
        smaa_o(MATRIX, TYPES, ordinal_criteria=[7], num_samples=100)
