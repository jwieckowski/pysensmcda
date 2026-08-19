# Copyright (C) 2026 Bartosz Paradowski

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from ..validator import Validator

__all__ = ["central_weights_plot"]


def central_weights_plot(
    central_weights: np.ndarray,
    weight_min: np.ndarray | None = None,
    weight_max: np.ndarray | None = None,
    acceptability: np.ndarray | None = None,
    title: str = "Central weight vectors",
    xlabel: str = "Criteria",
    ylabel: str = "Weight",
    labels: list | None = None,
    criteria_labels: list | None = None,
    percentage: bool = True,
    bounds_style: str = "errorbar",
    palette: str = "tab10",
    figsize: tuple = (10, 6),
    label_fontsize: int = 10,
    title_fontsize: int = 12,
    ticks_labels_fontsize: int = 9,
    ax: plt.Axes = None,
) -> plt.Axes:
    """
    Plot central weight vectors and optional favourable-weight bounds.

    Displays one central weight profile per alternative. Alternatives with central
    weights containing only `NaN` values are omitted.

    Parameters:
    ------------
    central_weights : np.ndarray
        Central weight vectors with shape `(m, n)`, for example returned by
        `pysensmcda.smaa.central_weights`.
    weight_min : np.ndarray, optional
        Lower favourable-weight bounds with shape `(m, n)`.
    weight_max : np.ndarray, optional
        Upper favourable-weight bounds with shape `(m, n)`.
    acceptability : np.ndarray, optional
        Acceptability indices with shape `(m,)` displayed in the legend.
    title : str, optional
        Plot title.
    xlabel : str, optional
        Label for the x-axis.
    ylabel : str, optional
        Label for the y-axis.
    labels : list, optional
        Names of the alternatives. Defaults to $A_1$, $A_2$, ...
    criteria_labels : list, optional
        Names of the criteria. Defaults to $C_1$, $C_2$, ...
    percentage : bool, optional
        Whether to display weights as percentages.
    bounds_style : str, optional
        Style used to display weight bounds. `'errorbar'` draws vertical error
        bars; `'band'` fills the region between bounds.
    palette : str, optional
        Seaborn palette used to colour the alternatives.
    figsize : tuple, optional
        Figure size in inches as `(width, height)`.
    label_fontsize : int, optional
        Font size for axis labels.
    title_fontsize : int, optional
        Font size for the title.
    ticks_labels_fontsize : int, optional
        Font size for the xticks and yticks labels.
    ax : plt.Axes, optional
        Axes used for plotting. If `None`, creates a new figure and axes.

    Returns:
    ---------
    plt.Axes
        Axes containing the plot.

    Examples:
    ----------
    >>> from pysensmcda.smaa import smaa2
    >>> results = smaa2(TOPSIS(), matrix, types, matrix_samples=samples, seed=0)
    >>> central_weights_plot(results.central_weights, results.weight_min, results.weight_max,
    ...                      acceptability=results.acceptability)
    >>>
    >>> # sample extremes span almost the whole simplex; quantile bounds read better
    >>> from pysensmcda.smaa import weight_bounds
    >>> low, high = weight_bounds(results.simulation, quantile=0.1)
    >>> central_weights_plot(results.central_weights, low, high)
    """
    Validator.is_type_valid(central_weights, np.ndarray, "central_weights")
    Validator.is_type_valid(title, str, "title")
    Validator.is_type_valid(percentage, bool, "percentage")
    Validator.is_in_list(bounds_style, ["errorbar", "band"], "bounds_style")
    Validator.is_type_valid(figsize, tuple, "figsize")
    if ax is not None:
        Validator.is_type_valid(ax, plt.Axes, "ax")

    centres = np.atleast_2d(np.asarray(central_weights, dtype=float))
    m, n = centres.shape
    for bound, name in ((weight_min, "weight_min"), (weight_max, "weight_max")):
        if bound is not None:
            Validator.is_type_valid(bound, np.ndarray, name)
            Validator.is_shape_equal(np.shape(bound), (m, n), name, "central_weights")

    if labels is None:
        labels = [f"$A_{{{i + 1}}}$" for i in range(m)]
    if criteria_labels is None:
        criteria_labels = [f"$C_{{{j + 1}}}$" for j in range(n)]
    Validator.is_shape_equal(len(labels), m, "labels", "alternatives")
    Validator.is_shape_equal(len(criteria_labels), n, "criteria_labels", "criteria")

    if ax is None:
        plt.figure(figsize=figsize)
        ax = plt.gca()

    scale = 100 if percentage else 1
    colors = sns.color_palette(palette, n_colors=m)
    x = np.arange(n)
    drawn = [i for i in range(m) if not np.isnan(centres[i]).all()]
    has_bounds = weight_min is not None and weight_max is not None
    spread = 0.5 if len(drawn) > 1 else 0.0

    for position, i in enumerate(drawn):
        label = labels[i]
        if acceptability is not None:
            label = f"{label} ({acceptability[i] * 100:.0f}%)" if percentage else f"{label} ({acceptability[i]:.2f})"

        offset = 0.0
        if has_bounds and bounds_style == "errorbar":
            offset = spread * (position / max(len(drawn) - 1, 1) - 0.5)
            low = (centres[i] - np.asarray(weight_min)[i]) * scale
            high = (np.asarray(weight_max)[i] - centres[i]) * scale
            ax.errorbar(
                x + offset,
                centres[i] * scale,
                yerr=np.vstack([low, high]),
                fmt="none",
                ecolor=colors[i],
                elinewidth=1.2,
                capsize=3,
                alpha=0.7,
                zorder=1,
            )
        elif has_bounds:
            ax.fill_between(
                x,
                np.asarray(weight_min)[i] * scale,
                np.asarray(weight_max)[i] * scale,
                color=colors[i],
                alpha=0.12,
                linewidth=0,
            )

        ax.plot(
            x + offset,
            centres[i] * scale,
            marker="o",
            markersize=5,
            linewidth=1.6,
            color=colors[i],
            label=label,
            zorder=2,
        )

    ax.set_xticks(x, criteria_labels, fontsize=ticks_labels_fontsize)
    ax.tick_params(axis="y", labelsize=ticks_labels_fontsize)
    ax.set_xlabel(xlabel, fontsize=label_fontsize)
    ax.set_ylabel(f"{ylabel} [%]" if percentage else ylabel, fontsize=label_fontsize)
    ax.set_title(title, fontsize=title_fontsize)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=ticks_labels_fontsize)

    return ax
