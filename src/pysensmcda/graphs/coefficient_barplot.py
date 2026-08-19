# Copyright (C) 2026 Bartosz Paradowski

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from ..validator import Validator

__all__ = ["coefficient_barplot"]


def coefficient_barplot(
    coefficients: np.ndarray,
    title: str = "",
    xlabel: str = "Alternatives",
    ylabel: str = "Coefficient",
    labels: list | None = None,
    cmap: str = "Blues",
    annotate: bool = True,
    fmt: str = "%.2f",
    sort: bool = False,
    reference_line: float | None = None,
    figsize: tuple = (8, 5),
    label_fontsize: int = 10,
    title_fontsize: int = 12,
    ticks_labels_fontsize: int = 9,
    ax: plt.Axes = None,
) -> plt.Axes:
    """
    Plot one coefficient per alternative as a colour-graded bar chart.

    Bar height and colour represent coefficient values. Alternatives with `NaN`
    coefficients are omitted.

    Parameters:
    ------------
    coefficients : np.ndarray
        Values with shape `(m,)`, one per alternative.
    title : str, optional
        Plot title.
    xlabel : str, optional
        Label for the x-axis.
    ylabel : str, optional
        Label for the y-axis.
    labels : list, optional
        Names of the alternatives. Defaults to $A_1$, $A_2$, ...
    cmap : str, optional
        Colormap used to colour bars by value.
    annotate : bool, optional
        If True, write the value above each bar.
    fmt : str, optional
        String formatting code used for the annotations.
    sort : bool, optional
        Order the bars by decreasing value instead of keeping the original order.
    reference_line : float, optional
        Y-coordinate of an optional horizontal reference line.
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
    >>> from pysensmcda.eors import criterion_sensitivity_index, fragility_index
    >>> fi = fragility_index(criterion_sensitivity_index(sensitivity))
    >>> coefficient_barplot(fi, title='Fragility index', ylabel='Fragility')
    """
    Validator.is_type_valid(coefficients, np.ndarray, "coefficients")
    Validator.is_type_valid(title, str, "title")
    Validator.is_type_valid(annotate, bool, "annotate")
    Validator.is_type_valid(sort, bool, "sort")
    Validator.is_type_valid(figsize, tuple, "figsize")
    if ax is not None:
        Validator.is_type_valid(ax, plt.Axes, "ax")

    values = np.asarray(coefficients, dtype=float).ravel()
    m = len(values)

    if labels is None:
        labels = [f"$A_{{{i + 1}}}$" for i in range(m)]
    Validator.is_shape_equal(len(labels), m, "labels", "alternatives")

    if sort:
        order = np.argsort(-np.nan_to_num(values, nan=-np.inf))
        values = values[order]
        labels = [labels[i] for i in order]

    if ax is None:
        plt.figure(figsize=figsize)
        ax = plt.gca()

    finite = values[np.isfinite(values)]
    low = finite.min() if len(finite) else 0.0
    high = finite.max() if len(finite) else 1.0
    span = high - low if high > low else 1.0
    colours = plt.get_cmap(cmap)(0.25 + 0.7 * (np.nan_to_num(values, nan=low) - low) / span)

    bars = ax.bar(np.arange(m), np.nan_to_num(values), color=colours, edgecolor="white", linewidth=0.6)
    if annotate:
        ax.bar_label(bars, fmt=fmt, padding=2, fontsize=ticks_labels_fontsize)
    if reference_line is not None:
        ax.axhline(reference_line, color="#404040", linestyle="--", linewidth=1)

    ax.set_xticks(np.arange(m), labels, fontsize=ticks_labels_fontsize)
    ax.tick_params(axis="y", labelsize=ticks_labels_fontsize)
    ax.set_xlabel(xlabel, fontsize=label_fontsize)
    ax.set_ylabel(ylabel, fontsize=label_fontsize)
    ax.set_title(title, fontsize=title_fontsize)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)
    sns.despine(ax=ax)

    return ax
