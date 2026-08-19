# Copyright (c) 2026 Bartosz Paradowski

import matplotlib.pyplot as plt
import numpy as np
from pytest import raises

from pysensmcda.graphs import central_weights_plot


def test_central_weights_plot_returns_axes(smaa2_results):
    assert isinstance(central_weights_plot(smaa2_results.central_weights), plt.Axes)


def test_central_weights_plot_skips_undefined_alternatives(smaa2_results):
    weights = smaa2_results.central_weights.copy()
    weights[0] = np.nan
    ax = central_weights_plot(weights)
    defined = (~np.isnan(weights).any(axis=1)).sum()
    assert len(ax.lines) == defined


def test_central_weights_plot_draws_error_bars_by_default(smaa2_results):
    ax = central_weights_plot(smaa2_results.central_weights, smaa2_results.weight_min, smaa2_results.weight_max)
    assert len(ax.containers) > 0  # errorbar containers


def test_central_weights_plot_band_style_fills_instead(smaa2_results):
    ax = central_weights_plot(
        smaa2_results.central_weights, smaa2_results.weight_min, smaa2_results.weight_max, bounds_style="band"
    )
    assert len(ax.collections) > 0


def test_central_weights_plot_acceptability_appears_in_the_legend(smaa2_results):
    ax = central_weights_plot(smaa2_results.central_weights, acceptability=smaa2_results.acceptability)
    assert any("%" in text.get_text() for text in ax.get_legend().get_texts())


def test_central_weights_plot_criteria_labels(smaa2_results):
    labels = [f"crit{j}" for j in range(5)]
    ax = central_weights_plot(smaa2_results.central_weights, criteria_labels=labels)
    assert [label.get_text() for label in ax.get_xticklabels()] == labels


def test_central_weights_plot_mismatched_bounds_error(smaa2_results):
    with raises(ValueError):
        central_weights_plot(smaa2_results.central_weights, weight_min=np.zeros((2, 2)), weight_max=np.ones((2, 2)))


def test_central_weights_plot_unknown_style_error(smaa2_results):
    with raises(ValueError):
        central_weights_plot(smaa2_results.central_weights, bounds_style="ribbon")
