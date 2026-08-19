# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pymcdm.methods import TOPSIS
from pytest import raises

from pysensmcda.eors import LocalSensitivityResults, local_sensitivity


def test_local_sensitivity_shapes(sensitivity):
    assert isinstance(sensitivity, LocalSensitivityResults)
    assert sensitivity.preference_sensitivity.shape == (6, 5)
    assert sensitivity.confidence_sensitivity.shape == (6, 5)
    assert sensitivity.anchors.shape == (6, 5)
    assert sensitivity.cri.shape == (6,)


def test_local_sensitivity_anchors_are_feasible_weight_vectors(sensitivity):
    assert np.allclose(sensitivity.anchors.sum(axis=1), 1)
    assert np.all(sensitivity.anchors >= -1e-12)


def test_local_sensitivity_baseline_is_estimated_locally(sensitivity, eors_results):
    # the baseline must come from the same estimator and support as the perturbed value; had it
    # come from the global run, the two would agree by construction
    assert not np.allclose(sensitivity.baseline_confidence, eors_results.doc_aggregate)


def test_local_sensitivity_converges_as_the_step_shrinks(matrix, types, eors_results):
    # a well posed finite difference settles down; a baseline taken from a different support
    # leaves a constant bias that grows like 1 / delta
    magnitudes = [
        np.abs(
            local_sensitivity(
                TOPSIS(), matrix, types, eors_results, delta=step, num_samples=100, seed=0
            ).preference_sensitivity
        ).max()
        for step in (0.04, 0.02, 0.01, 0.005)
    ]
    assert max(magnitudes) / min(magnitudes) < 2.0


def test_local_sensitivity_global_baseline_would_diverge(matrix, types, eors_results):
    steps = (0.04, 0.005)
    bias = [
        np.abs(
            local_sensitivity(
                TOPSIS(), matrix, types, eors_results, delta=step, num_samples=100, seed=0
            ).baseline_preference
            - eors_results.preference
        ).max()
        / step
        for step in steps
    ]
    assert bias[1] / bias[0] > 4


def test_local_sensitivity_rescales_the_band_to_the_neighbourhood(sensitivity, eors_results):
    assert np.all(sensitivity.cri < eors_results.cri)


def test_local_sensitivity_confidence_is_not_saturated(sensitivity, eors_results):
    # a band calibrated for the whole weight space would swallow every local sample
    resolvable = eors_results.cri < np.ptp(eors_results.preferences, axis=0)
    assert np.all(sensitivity.baseline_confidence[resolvable] < 0.99)


def test_local_sensitivity_is_reproducible(matrix, types, eors_results):
    first = local_sensitivity(TOPSIS(), matrix, types, eors_results, num_samples=100, seed=0)
    second = local_sensitivity(TOPSIS(), matrix, types, eors_results, num_samples=100, seed=0)
    assert np.array_equal(first.preference_sensitivity, second.preference_sensitivity)


def test_local_sensitivity_explicit_band(matrix, types, eors_results):
    result = local_sensitivity(TOPSIS(), matrix, types, eors_results, cri=0.02, num_samples=80, seed=0)
    assert np.allclose(result.cri, 0.02)


def test_local_sensitivity_doc_choice_changes_the_matrix(matrix, types, eors_results):
    single = local_sensitivity(TOPSIS(), matrix, types, eors_results, doc="single", num_samples=100, seed=0)
    cross = local_sensitivity(TOPSIS(), matrix, types, eors_results, doc="cross", num_samples=100, seed=0)
    assert not np.allclose(single.confidence_sensitivity, cross.confidence_sensitivity)


def test_local_sensitivity_unknown_doc_error(matrix, types, eors_results):
    with raises(ValueError):
        local_sensitivity(TOPSIS(), matrix, types, eors_results, doc="holistic")


def test_local_sensitivity_requires_eors_results(matrix, types):
    with raises(TypeError):
        local_sensitivity(TOPSIS(), matrix, types, "not results")
