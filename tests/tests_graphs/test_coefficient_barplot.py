# Copyright (c) 2026 Bartosz Paradowski

import matplotlib.pyplot as plt
import numpy as np
from pytest import raises

from pysensmcda.graphs import coefficient_barplot


def test_coefficient_barplot_returns_axes():
    assert isinstance(coefficient_barplot(np.array([1.0, 2.0, 3.0])), plt.Axes)


def test_coefficient_barplot_draws_one_bar_per_value():
    ax = coefficient_barplot(np.array([1.0, 2.0, 3.0]))
    assert len(ax.containers[0]) == 3


def test_coefficient_barplot_bar_heights_match_the_values():
    values = np.array([0.4, 0.9, 0.1])
    ax = coefficient_barplot(values)
    assert np.allclose([patch.get_height() for patch in ax.containers[0]], values)


def test_coefficient_barplot_sorting_orders_by_value():
    ax = coefficient_barplot(np.array([0.4, 0.9, 0.1]), sort=True)
    heights = [patch.get_height() for patch in ax.containers[0]]
    assert heights == sorted(heights, reverse=True)


def test_coefficient_barplot_annotations():
    ax = coefficient_barplot(np.array([0.4, 0.9]), annotate=True)
    assert len(ax.texts) == 2


def test_coefficient_barplot_reference_line():
    plain = len(coefficient_barplot(np.array([0.4, 0.9])).lines)
    plt.close("all")
    ax = coefficient_barplot(np.array([0.4, 0.9]), reference_line=0.5)
    assert len(ax.lines) == plain + 1


def test_coefficient_barplot_handles_nan_values():
    ax = coefficient_barplot(np.array([1.0, np.nan, 2.0]))
    assert len(ax.containers[0]) == 3


def test_coefficient_barplot_negative_values():
    values = np.array([-0.5, 0.3])
    ax = coefficient_barplot(values, reference_line=0)
    assert np.allclose([patch.get_height() for patch in ax.containers[0]], values)


def test_coefficient_barplot_mismatched_labels_error():
    with raises(ValueError):
        coefficient_barplot(np.array([1.0, 2.0]), labels=["only one"])
