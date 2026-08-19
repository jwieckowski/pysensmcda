# Copyright (C) 2026 Bartosz Paradowski

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable

from ..validator import Validator

__all__ = ["ranking_ranges"]


def ranking_ranges(
    rankings: np.ndarray,
    coefficients: np.ndarray | None = None,
    reference: np.ndarray | None = None,
    title: str = "",
    ylabel: str = "Ranking",
    coefficient_label: str = "",
    labels: list | None = None,
    show_median: bool = True,
    range_color: str = "#819cc7",
    coefficient_color: str = "green",
    coefficient_grid_step: float = 0.05,
    legend: bool = True,
    figsize: tuple = (7, 5),
    label_fontsize: int = 10,
    title_fontsize: int = 12,
    ticks_labels_fontsize: int = 9,
    ax: plt.Axes = None,
) -> plt.Axes:
    """Plot ranking-position ranges and optional robustness coefficients.

    Shows the best, worst, and optionally median position of each alternative
    across rankings. Reference positions can be marked, and coefficients can be
    displayed in a panel above the range plot.

    Parameters:
    ------------
    rankings : np.ndarray
        Rankings with shape `(n_rankings, m)`, where rows represent rankings and
        columns represent alternatives.
    coefficients : np.ndarray, optional
        Coefficients with shape `(m,)` displayed above the range plot.
    reference : np.ndarray, optional
        Reference positions with shape `(m,)` marked with stars.
    title : str, optional
        Figure title.
    ylabel : str, optional
        Label for the y-axis of the ranges.
    coefficient_label : str, optional
        Label for the y-axis of the coefficient panel, for example 'RS' or 'BP'.
    labels : list, optional
        Names of the alternatives. Defaults to $A_1$, $A_2$, ...
    show_median : bool, optional
        Mark the median position of each alternative.
    range_color : str, optional
        Colour of the range segments.
    coefficient_color : str, optional
        Colour of the coefficient panel.
    coefficient_grid_step : float, optional
        Spacing of the y-ticks in the coefficient panel.
    legend : bool, optional
        Draw a legend above the figure.
    figsize : tuple, optional
        Figure size (width, height) in inches.
    label_fontsize : int, optional
        Font size for axis labels.
    title_fontsize : int, optional
        Font size for the title.
    ticks_labels_fontsize : int, optional
        Font size for the xticks and yticks labels.
    ax : plt.Axes, optional
        Axes used for the ranking ranges. If `None`, creates a new figure and axes.

    Returns:
    ---------
    plt.Axes
        Axes containing the ranking-range plot.

    Examples:
    ----------
    >>> from pysensmcda.robustness import rs_coefficient
    >>> ranking_ranges(results.rankings, rs_coefficient(results.rankings),
    ...                coefficient_label='RS', title='TOPSIS')
    """
    Validator.is_type_valid(rankings, np.ndarray, "rankings")
    Validator.is_type_valid(title, str, "title")
    Validator.is_type_valid(show_median, bool, "show_median")
    Validator.is_type_valid(figsize, tuple, "figsize")
    if ax is not None:
        Validator.is_type_valid(ax, plt.Axes, "ax")

    values = np.atleast_2d(np.asarray(rankings, dtype=float))
    if values.ndim != 2:
        raise ValueError(f"rankings should be 2D of shape (n_rankings, m), got {values.ndim}D")
    m = values.shape[1]

    if labels is None:
        labels = [f"$A_{{{i + 1}}}$" for i in range(m)]
    Validator.is_shape_equal(len(labels), m, "labels", "alternatives")
    if coefficients is not None:
        Validator.is_shape_equal(len(np.ravel(coefficients)), m, "coefficients", "alternatives")
    if reference is not None:
        Validator.is_shape_equal(len(np.ravel(reference)), m, "reference", "alternatives")

    if ax is None:
        plt.figure(figsize=figsize)
        ax = plt.gca()

    lowest = values.min(axis=0)
    highest = values.max(axis=0)
    middle = np.median(values, axis=0)
    x = np.arange(m)

    for i in range(m):
        ax.plot([x[i]] * 2, [lowest[i], highest[i]], linewidth=3, alpha=0.75, color=range_color, zorder=1)
        ax.scatter(x[i], lowest[i], marker="o", s=60, color="#404040", zorder=2)
        ax.scatter(x[i], highest[i], marker="o", s=60, color="#404040", zorder=2)
        if show_median:
            ax.scatter(x[i], middle[i], marker="s", s=70, color="#c7c7c7", edgecolor="#909090", zorder=3)
        if reference is not None:
            ax.scatter(x[i], np.ravel(reference)[i], marker="*", s=130, color="#ffb000", edgecolor="k", zorder=4)

    ax.set_xticks(x, labels, fontsize=ticks_labels_fontsize)
    ax.tick_params(axis="y", labelsize=ticks_labels_fontsize)
    ax.set_ylabel(ylabel, fontsize=label_fontsize)
    ax.set_ylim(highest.max() + 0.5, lowest.min() - 0.5)  # position 1 on top
    ax.set_xlim(-0.6, m - 0.4)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    if coefficients is not None:
        panel = make_axes_locatable(ax).append_axes("top", size="28%", pad=0.12)
        scores = np.ravel(np.asarray(coefficients, dtype=float))
        panel.plot(x, scores, linestyle="--", marker="D", markersize=5, linewidth=1, color=coefficient_color)
        panel.fill_between(x, np.nanmin(scores) - 0.5, scores, color=coefficient_color, alpha=0.2)
        spacing = (np.nanmax(scores) - np.nanmin(scores)) * 0.1 + 0.01
        for i, score in enumerate(scores):
            if np.isfinite(score):
                panel.text(
                    x[i],
                    score - spacing,
                    f"{score:0.3f}",
                    color=coefficient_color,
                    ha="center",
                    va="top",
                    fontsize=ticks_labels_fontsize - 1,
                )
        panel.set_ylabel(coefficient_label, fontsize=label_fontsize)
        panel.set_xlim(ax.get_xlim())
        panel.set_ylim(np.nanmin(scores) - coefficient_grid_step, np.nanmax(scores) + coefficient_grid_step)
        panel.set_yticks(
            np.arange(
                np.nanmin(scores) // coefficient_grid_step * coefficient_grid_step,
                np.nanmax(scores) + coefficient_grid_step,
                coefficient_grid_step,
            )
        )
        panel.tick_params(bottom=False, labelbottom=False, labelsize=ticks_labels_fontsize)
        panel.grid(axis="x", visible=False)
        panel.grid(axis="y", linestyle="--", alpha=0.5)
        panel.set_axisbelow(True)
        panel.set_title(title, fontsize=title_fontsize)
    elif title:
        ax.set_title(title, fontsize=title_fontsize)

    if legend:
        handles = [
            Line2D([0], [0], color=range_color, linewidth=3, label="Positions range"),
            Line2D([0], [0], marker="o", markersize=8, color="#404040", linestyle="None", label="Min / max"),
        ]
        if show_median:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="s",
                    markersize=9,
                    color="#c7c7c7",
                    markeredgecolor="#909090",
                    linestyle="None",
                    label="Median",
                )
            )
        if reference is not None:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="*",
                    markersize=12,
                    color="#ffb000",
                    markeredgecolor="k",
                    linestyle="None",
                    label="Reference",
                )
            )
        ax.figure.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.03),
            ncols=len(handles),
            fontsize=ticks_labels_fontsize,
            frameon=False,
        )

    return ax
