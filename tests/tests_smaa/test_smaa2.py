# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pymcdm.methods import TOPSIS, VIKOR
from pytest import raises

from pysensmcda.smaa import SMAA2Results, rank_acceptability, smaa2


def test_smaa2_returns_the_full_measure_set(smaa2_results):
    assert isinstance(smaa2_results, SMAA2Results)
    assert smaa2_results.rank_acceptability.shape == (6, 6)
    assert smaa2_results.acceptability.shape == (6,)
    assert smaa2_results.central_weights.shape == (6, 5)
    assert smaa2_results.weight_min.shape == (6, 5)
    assert smaa2_results.holistic_acceptability.shape == (6,)
    assert smaa2_results.kbr_acceptability.shape == (6, 6)


def test_smaa2_acceptability_is_the_first_column(smaa2_results):
    assert np.allclose(smaa2_results.acceptability, smaa2_results.rank_acceptability[:, 0])


def test_smaa2_measures_agree_with_the_standalone_functions(smaa2_results):
    assert np.allclose(rank_acceptability(smaa2_results.simulation), smaa2_results.rank_acceptability)


def test_smaa2_keeps_the_simulation_for_further_measures(smaa2_results):
    assert smaa2_results.simulation.stores_history
    assert smaa2_results.simulation.n_samples == 2000


def test_smaa2_cross_confidence_is_off_by_default(smaa2_results):
    assert smaa2_results.cross_confidence_factors is None


def test_smaa2_cross_confidence_on_request(matrix, types, matrix_samples):
    results = smaa2(
        TOPSIS(), matrix, types, num_samples=2000, matrix_samples=matrix_samples, cross_confidence=True, seed=0
    )
    assert results.cross_confidence_factors.shape == (6, 6)
    assert np.allclose(np.diag(results.cross_confidence_factors), results.confidence_factors, equal_nan=True)


def test_smaa2_cross_confidence_needs_uncertainty(matrix, types):
    with raises(ValueError, match="matrix_samples"):
        smaa2(TOPSIS(), matrix, types, num_samples=100, cross_confidence=True, seed=0)


def test_smaa2_works_with_any_mcda_method(matrix, types):
    # the rank function only compares preference values, so the method is a free parameter
    results = smaa2(VIKOR(), matrix, types, num_samples=500, seed=0)
    assert np.allclose(results.rank_acceptability.sum(axis=1), 1)
    assert results.simulation.reverse_ranking is False


def test_smaa2_metaweights_choice_changes_the_holistic_index(matrix, types):
    centroid = smaa2(TOPSIS(), matrix, types, num_samples=500, seed=0).holistic_acceptability
    elitist = smaa2(TOPSIS(), matrix, types, num_samples=500, metaweights_kind="elitist", seed=0)
    assert not np.allclose(centroid, elitist.holistic_acceptability)


def test_smaa2_is_reproducible(matrix, types):
    first = smaa2(TOPSIS(), matrix, types, num_samples=300, seed=1)
    second = smaa2(TOPSIS(), matrix, types, num_samples=300, seed=1)
    assert np.array_equal(first.rank_acceptability, second.rank_acceptability)
