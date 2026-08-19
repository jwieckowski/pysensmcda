# Copyright (c) 2026 Bartosz Paradowski

import matplotlib.pyplot as plt
import numpy as np
from pytest import raises

from pysensmcda.graphs import ranking_ranges
from pysensmcda.robustness import bp_coefficient, rs_coefficient


def test_ranking_ranges_returns_axes(rankings):
    assert isinstance(ranking_ranges(rankings), plt.Axes)


def test_ranking_ranges_draws_a_segment_per_alternative(rankings):
    ax = ranking_ranges(rankings)
    assert len(ax.lines) == 4


def test_ranking_ranges_segments_span_the_observed_positions(rankings):
    ax = ranking_ranges(rankings)
    for i, line in enumerate(ax.lines):
        low, high = line.get_ydata()
        assert np.isclose(low, rankings[:, i].min())
        assert np.isclose(high, rankings[:, i].max())


def test_ranking_ranges_puts_the_best_position_on_top(rankings):
    ax = ranking_ranges(rankings)
    bottom, top = ax.get_ylim()
    assert bottom > top  # inverted axis


def test_ranking_ranges_coefficient_panel_is_added(rankings):
    without = len(ranking_ranges(rankings).figure.axes)
    plt.close("all")
    ax = ranking_ranges(rankings, rs_coefficient(rankings), coefficient_label="RS")
    assert len(ax.figure.axes) == without + 1


def test_ranking_ranges_reference_markers(rankings):
    plain = ranking_ranges(rankings)
    plain_markers = len(plain.collections)
    plt.close("all")
    ax = ranking_ranges(rankings, reference=np.array([1, 2, 3, 4]))
    assert len(ax.collections) > plain_markers


def test_ranking_ranges_median_can_be_hidden(rankings):
    with_median = len(ranking_ranges(rankings).collections)
    plt.close("all")
    without = len(ranking_ranges(rankings, show_median=False).collections)
    assert without < with_median


def test_ranking_ranges_works_with_bp_coefficients(eors_results):
    ax = ranking_ranges(
        eors_results.rankings,
        bp_coefficient(eors_results.rankings, eors_results.ranking),
        reference=eors_results.ranking,
        coefficient_label="BP",
        coefficient_grid_step=0.25,
    )
    assert isinstance(ax, plt.Axes)


def test_ranking_ranges_constant_rankings():
    ax = ranking_ranges(np.tile([1, 2, 3], (5, 1)))
    assert len(ax.lines) == 3


def test_ranking_ranges_mismatched_coefficients_error(rankings):
    with raises(ValueError):
        ranking_ranges(rankings, np.array([0.5, 0.5]))


def test_ranking_ranges_three_dimensional_error():
    with raises(ValueError):
        ranking_ranges(np.zeros((2, 2, 2)))
