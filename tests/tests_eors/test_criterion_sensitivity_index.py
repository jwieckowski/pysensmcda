# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.eors import criterion_sensitivity_index


def test_criterion_sensitivity_index_is_bounded(sensitivity):
    values = criterion_sensitivity_index(sensitivity)
    assert values.shape == (6, 5)
    assert np.all((values >= 0) & (values <= 1))


def test_criterion_sensitivity_index_alpha_selects_the_source(sensitivity):
    preference_only = criterion_sensitivity_index(sensitivity, alpha=1.0)
    magnitudes = np.abs(sensitivity.preference_sensitivity)
    assert np.allclose(preference_only, magnitudes / magnitudes.max())

    confidence_only = criterion_sensitivity_index(sensitivity, alpha=0.0)
    magnitudes = np.abs(sensitivity.confidence_sensitivity)
    assert np.allclose(confidence_only, magnitudes / magnitudes.max())


def test_criterion_sensitivity_index_discards_direction(sensitivity):
    # normalisation is applied to magnitudes, so the index says how strongly, not which way
    assert np.all(criterion_sensitivity_index(sensitivity) >= 0)


def test_criterion_sensitivity_index_reaches_one_somewhere(sensitivity):
    values = criterion_sensitivity_index(sensitivity, alpha=1.0)
    assert np.isclose(values.max(), 1.0)


def test_criterion_sensitivity_index_handles_an_all_zero_matrix(sensitivity):
    from dataclasses import replace

    flat = replace(sensitivity, confidence_sensitivity=np.zeros_like(sensitivity.confidence_sensitivity))
    values = criterion_sensitivity_index(flat, alpha=0.5)
    assert np.all(np.isfinite(values))


def test_criterion_sensitivity_index_invalid_alpha_error(sensitivity):
    with raises(ValueError):
        criterion_sensitivity_index(sensitivity, alpha=2.0)


def test_criterion_sensitivity_index_requires_results(sensitivity):
    with raises(TypeError):
        criterion_sensitivity_index(sensitivity.preference_sensitivity)
