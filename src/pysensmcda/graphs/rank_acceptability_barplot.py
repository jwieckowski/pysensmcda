# Copyright (C) 2026 Bartosz Paradowski

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from ..validator import Validator

__all__ = ["rank_acceptability_barplot"]


def rank_acceptability_barplot(
    indices: np.ndarray,
    title: str = "Rank acceptability indices",
    xlabel: str = "Alternatives",
    ylabel: str = "Acceptability",
    labels: list | None = None,
    cmap: str = "Blues_r",
    sort_by: str | None = None,
    annotate_threshold: float | None = 0.05,
    percentage: bool = True,
    legend_kwargs: dict | None = None,
    figsize: tuple = (10, 6),
    label_fontsize: int = 10,
    title_fontsize: int = 12,
    ticks_labels_fontsize: int = 9,
    ax: plt.Axes = None,
) -> plt.Axes:
    """Plot rank acceptability indices as stacked bars.

    Creates one bar per alternative, with segments representing acceptability at
    each rank position.

    Parameters:
    ------------
    indices : np.ndarray
        Rank acceptability indices with shape `(m, m)`, where rows represent
        alternatives and columns represent rank positions.
    title : str, optional
        Plot title.
    xlabel : str, optional
        Label for the x-axis.
    ylabel : str, optional
        Label for the y-axis.
    labels : list, optional
        Names of the alternatives. Defaults to $A_1$, $A_2$, ...
    cmap : str, optional
        Colormap used to shade positions from best to worst.
    sort_by : str, optional
        'first' orders alternatives by first-rank acceptability, 'holistic' by an average
        position, None keeps the original order.
    annotate_threshold : float, optional
        Segments at or above this share get a numeric label; None disables annotation.
    percentage : bool, optional
        Express values as percentages rather than fractions.
    legend_kwargs : dict, optional
        Additional keyword arguments for the legend.
    figsize : tuple, optional
        Figure size (width, height) in inches.
    label_fontsize : int, optional
        Font size for axis labels.
    title_fontsize : int, optional
        Font size for the title.
    ticks_labels_fontsize : int, optional
        Font size for the xticks and yticks labels.
    ax : plt.Axes, optional
        The axes on which to draw. If not provided, a new figure will be created.

    Returns:
    ---------
    plt.Axes

    Examples:
    ----------
    >>> from pysensmcda.smaa import simulate, rank_acceptability
    >>> result = simulate(TOPSIS(), matrix, types, num_samples=10000, seed=0)
    >>> rank_acceptability_barplot(rank_acceptability(result), sort_by='first')
    """
    Validator.is_type_valid(indices, np.ndarray, "indices")
    Validator.is_type_valid(title, str, "title")
    Validator.is_type_valid(xlabel, str, "xlabel")
    Validator.is_type_valid(ylabel, str, "ylabel")
    Validator.is_type_valid(cmap, str, "cmap")
    Validator.is_type_valid(percentage, bool, "percentage")
    Validator.is_type_valid(figsize, tuple, "figsize")
    if sort_by is not None:
        Validator.is_in_list(sort_by, ["first", "holistic"], "sort_by")
    if annotate_threshold is not None:
        Validator.is_in_range(annotate_threshold, 0, 1, "annotate_threshold")
    if ax is not None:
        Validator.is_type_valid(ax, plt.Axes, "ax")

    values = np.atleast_2d(np.asarray(indices, dtype=float))
    m, positions = values.shape

    if labels is None:
        labels = [f"$A_{{{i + 1}}}$" for i in range(m)]
    Validator.is_shape_equal(len(labels), m, "labels", "alternatives")

    order = np.arange(m)
    if sort_by == "first":
        order = np.argsort(-values[:, 0])
    elif sort_by == "holistic":
        order = np.argsort(values @ np.arange(1, positions + 1))

    values = values[order]
    labels = [labels[i] for i in order]
    scale = 100 if percentage else 1

    if ax is None:
        plt.figure(figsize=figsize)
        ax = plt.gca()

    colors = sns.color_palette(cmap, n_colors=positions)
    x = np.arange(m)
    bottom = np.zeros(m)
    for position in range(positions):
        heights = values[:, position] * scale
        ax.bar(
            x, heights, bottom=bottom, color=colors[position], edgecolor="white", linewidth=0.5, label=f"{position + 1}"
        )
        if annotate_threshold is not None:
            for i, height in enumerate(heights):
                if values[i, position] >= annotate_threshold:
                    text = f"{height:.0f}" if percentage else f"{height:.2f}"
                    ax.text(
                        x[i],
                        bottom[i] + height / 2,
                        text,
                        ha="center",
                        va="center",
                        fontsize=ticks_labels_fontsize - 1,
                        color="black",
                    )
        bottom += heights

    ax.set_xticks(x, labels, fontsize=ticks_labels_fontsize)
    ax.tick_params(axis="y", labelsize=ticks_labels_fontsize)
    ax.set_xlabel(xlabel, fontsize=label_fontsize)
    ax.set_ylabel(f"{ylabel} [%]" if percentage else ylabel, fontsize=label_fontsize)
    ax.set_title(title, fontsize=title_fontsize)
    ax.set_ylim(0, scale)
    ax.margins(x=0.01)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    default_legend = {
        "title": "Position",
        "bbox_to_anchor": (1.01, 1),
        "loc": "upper left",
        "fontsize": ticks_labels_fontsize,
    }
    ax.legend(**(default_legend | (legend_kwargs or {})))

    return ax
