# Copyright (c) 2026 Bartosz Paradowski

import matplotlib.pyplot as plt
import numpy as np
from pytest import raises

from pysensmcda.eors import criterion_sensitivity_index
from pysensmcda.graphs import sensitivity_heatmap


def test_sensitivity_heatmap_returns_axes(sensitivity):
    assert isinstance(sensitivity_heatmap(sensitivity.preference_sensitivity), plt.Axes)


def test_sensitivity_heatmap_labels_both_dimensions(sensitivity):
    ax = sensitivity_heatmap(sensitivity.preference_sensitivity)
    assert len(ax.get_xticklabels()) == 5
    assert len(ax.get_yticklabels()) == 6


def test_sensitivity_heatmap_centres_signed_matrices_on_zero(sensitivity):
    ax = sensitivity_heatmap(sensitivity.preference_sensitivity)
    low, high = ax.collections[0].get_clim()
    assert np.isclose(low, -high)


def test_sensitivity_heatmap_uses_a_sequential_scale_for_magnitudes(sensitivity):
    ax = sensitivity_heatmap(criterion_sensitivity_index(sensitivity))
    low, _ = ax.collections[0].get_clim()
    assert low >= 0


def test_sensitivity_heatmap_explicit_diverging_override(sensitivity):
    ax = sensitivity_heatmap(criterion_sensitivity_index(sensitivity), diverging=True)
    low, high = ax.collections[0].get_clim()
    assert np.isclose(low, -high)


def test_sensitivity_heatmap_annotations(sensitivity):
    ax = sensitivity_heatmap(sensitivity.preference_sensitivity, annotate=True)
    assert len(ax.texts) == 30


def test_sensitivity_heatmap_without_annotations(sensitivity):
    ax = sensitivity_heatmap(sensitivity.preference_sensitivity, annotate=False)
    assert len(ax.texts) == 0


def test_sensitivity_heatmap_custom_labels(sensitivity):
    ax = sensitivity_heatmap(sensitivity.preference_sensitivity, criteria_labels=[f"c{j}" for j in range(5)])
    assert [label.get_text() for label in ax.get_xticklabels()] == [f"c{j}" for j in range(5)]


def test_sensitivity_heatmap_mismatched_labels_error(sensitivity):
    with raises(ValueError):
        sensitivity_heatmap(sensitivity.preference_sensitivity, labels=["a"])
