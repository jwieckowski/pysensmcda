# Copyright (c) 2026 Bartosz Paradowski

import matplotlib.pyplot as plt
import numpy as np
from pytest import raises

from pysensmcda.graphs import rank_acceptability_barplot


def test_rank_acceptability_barplot_returns_axes(smaa2_results):
    ax = rank_acceptability_barplot(smaa2_results.rank_acceptability)
    assert isinstance(ax, plt.Axes)


def test_rank_acceptability_barplot_stacks_every_position(smaa2_results):
    ax = rank_acceptability_barplot(smaa2_results.rank_acceptability)
    assert len(ax.containers) == 6  # one stacked layer per position


def test_rank_acceptability_barplot_bars_reach_full_height(smaa2_results):
    # rows of the matrix sum to one, so every bar must fill the axis
    ax = rank_acceptability_barplot(smaa2_results.rank_acceptability)
    totals = np.zeros(6)
    for container in ax.containers:
        totals += np.array([patch.get_height() for patch in container])
    assert np.allclose(totals, 100)


def test_rank_acceptability_barplot_fractions_instead_of_percentages(smaa2_results):
    ax = rank_acceptability_barplot(smaa2_results.rank_acceptability, percentage=False)
    assert np.isclose(ax.get_ylim()[1], 1)


def test_rank_acceptability_barplot_sorting_reorders_labels(smaa2_results):
    unsorted = rank_acceptability_barplot(smaa2_results.rank_acceptability)
    order = [label.get_text() for label in unsorted.get_xticklabels()]
    plt.close("all")
    sorted_ax = rank_acceptability_barplot(smaa2_results.rank_acceptability, sort_by="first")
    assert [label.get_text() for label in sorted_ax.get_xticklabels()] != order


def test_rank_acceptability_barplot_custom_labels(smaa2_results):
    labels = [f"opt{i}" for i in range(6)]
    ax = rank_acceptability_barplot(smaa2_results.rank_acceptability, labels=labels)
    assert [label.get_text() for label in ax.get_xticklabels()] == labels


def test_rank_acceptability_barplot_accepts_an_existing_axes(smaa2_results):
    _, ax = plt.subplots()
    assert rank_acceptability_barplot(smaa2_results.rank_acceptability, ax=ax) is ax


def test_rank_acceptability_barplot_mismatched_labels_error(smaa2_results):
    with raises(ValueError):
        rank_acceptability_barplot(smaa2_results.rank_acceptability, labels=["a", "b"])


def test_rank_acceptability_barplot_unknown_sort_error(smaa2_results):
    with raises(ValueError):
        rank_acceptability_barplot(smaa2_results.rank_acceptability, sort_by="worst")
