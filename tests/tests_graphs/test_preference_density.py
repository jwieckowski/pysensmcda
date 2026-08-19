# Copyright (c) 2026 Bartosz Paradowski

import matplotlib.pyplot as plt
import numpy as np
from pytest import raises

from pysensmcda.graphs import preference_density


def test_preference_density_returns_one_axes_per_alternative(eors_results):
    axes = preference_density(eors_results.preferences, eors_results.kdes)
    assert len([panel for panel in axes if panel.get_visible()]) == 6


def test_preference_density_draws_a_curve_per_panel(eors_results):
    axes = preference_density(eors_results.preferences, eors_results.kdes)
    assert all(len(panel.lines) >= 1 for panel in axes[:6])


def test_preference_density_marks_the_representative_value(eors_results):
    without = preference_density(eors_results.preferences, eors_results.kdes)
    plain = len(without[0].lines)
    plt.close("all")
    with_marker = preference_density(eors_results.preferences, eors_results.kdes, eors_results.preference)
    assert len(with_marker[0].lines) == plain + 1


def test_preference_density_custom_layout(eors_results):
    axes = preference_density(eors_results.preferences, eors_results.kdes, ncols=2)
    assert axes[0].get_gridspec().ncols == 2


def test_preference_density_hides_unused_panels(eors_results):
    axes = preference_density(eors_results.preferences[:, :5], eors_results.kdes[:5], ncols=3)
    assert not axes[-1].get_visible()


def test_preference_density_handles_constant_preference():
    preferences = np.full((100, 2), 0.5)
    axes = preference_density(preferences, [None, None])
    assert all(len(panel.lines) == 0 for panel in axes[:2])


def test_preference_density_mismatched_kdes_error(eors_results):
    with raises(ValueError):
        preference_density(eors_results.preferences, eors_results.kdes[:2])
