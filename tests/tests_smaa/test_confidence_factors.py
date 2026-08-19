# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pymcdm.methods import TOPSIS
from pytest import raises, warns

from pysensmcda.smaa import central_weights, confidence_factors, cross_confidence_factors


def test_confidence_factors_shape_and_range(smaa2_results, matrix, types, matrix_samples):
    factors = confidence_factors(TOPSIS(), smaa2_results.central_weights, types, matrix_samples=matrix_samples)
    assert factors.shape == (6,)
    defined = ~np.isnan(factors)
    assert np.all((factors[defined] >= 0) & (factors[defined] <= 1))


def test_confidence_factors_undefined_where_central_weights_are(smaa2_results, types, matrix_samples):
    factors = confidence_factors(TOPSIS(), smaa2_results.central_weights, types, matrix_samples=matrix_samples)
    undefined = np.isnan(smaa2_results.central_weights).any(axis=1)
    assert np.isnan(factors[undefined]).all()


def test_confidence_factors_are_uninformative_without_uncertainty(matrix, types, simulation):
    # with deterministic criteria values the central weight vector makes an alternative with
    # non-zero acceptability the best one with certainty, so every defined factor equals 1
    centres = central_weights(simulation)
    with warns(UserWarning, match="deterministic"):
        factors = confidence_factors(TOPSIS(), centres, types, matrix=matrix)
    defined = ~np.isnan(factors)
    assert np.allclose(factors[defined], 1.0)


def test_confidence_factors_kbr_is_at_least_as_large(smaa2_results, types, matrix_samples):
    first = confidence_factors(TOPSIS(), smaa2_results.central_weights, types, matrix_samples=matrix_samples, k=1)
    third = confidence_factors(TOPSIS(), smaa2_results.central_weights, types, matrix_samples=matrix_samples, k=3)
    defined = ~np.isnan(first)
    assert np.all(third[defined] >= first[defined] - 1e-12)


def test_confidence_factors_requires_exactly_one_matrix_source(smaa2_results, matrix, types, matrix_samples):
    with raises(ValueError):
        confidence_factors(TOPSIS(), smaa2_results.central_weights, types)
    with raises(ValueError):
        confidence_factors(TOPSIS(), smaa2_results.central_weights, types, matrix, matrix_samples)


def test_cross_confidence_factors_diagonal_matches_confidence_factors(smaa2_results, types, matrix_samples):
    cross = cross_confidence_factors(TOPSIS(), smaa2_results.central_weights, types, matrix_samples)
    factors = confidence_factors(TOPSIS(), smaa2_results.central_weights, types, matrix_samples=matrix_samples)
    assert np.allclose(np.diag(cross), factors, equal_nan=True)


def test_cross_confidence_factors_columns_sum_to_one(smaa2_results, types, matrix_samples):
    # under a fixed weight vector exactly one alternative ranks first in every sample
    cross = cross_confidence_factors(TOPSIS(), smaa2_results.central_weights, types, matrix_samples)
    defined = ~np.isnan(cross).any(axis=0)
    assert np.allclose(cross[:, defined].sum(axis=0), 1)


def test_cross_confidence_factors_shape(smaa2_results, types, matrix_samples):
    cross = cross_confidence_factors(TOPSIS(), smaa2_results.central_weights, types, matrix_samples)
    assert cross.shape == (6, 6)
