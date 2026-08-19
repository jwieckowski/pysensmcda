# Copyright (C) 2026 Bartosz Paradowski

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from ..validator import Validator

__all__ = ["sensitivity_heatmap"]


def sensitivity_heatmap(
    sensitivity: np.ndarray,
    title: str = "Sensitivity",
    xlabel: str = "Criterion",
    ylabel: str = "Alternative",
    labels: list | None = None,
    criteria_labels: list | None = None,
    cmap: str | None = None,
    diverging: bool | None = None,
    annotate: bool = True,
    fmt: str = ".2f",
    linewidths: float = 0.5,
    cbar_kwargs: dict | None = None,
    figsize: tuple = (8, 6),
    label_fontsize: int = 10,
    title_fontsize: int = 12,
    ticks_labels_fontsize: int = 9,
    ax: plt.Axes = None,
) -> plt.Axes:
    """Plot an alternatives-by-criteria sensitivity matrix as a heatmap.

    Displays local sensitivity values for alternatives and criteria. Signed values
    can use a zero-centred diverging colour scale; non-negative values use a
    sequential scale by default.

    Parameters:
    ------------
    sensitivity : np.ndarray
        Sensitivity matrix with shape `(m, n)`, for example
        'LocalSensitivityResults.preference_sensitivity' or the output of
        'pysensmcda.eors.criterion_sensitivity_index'.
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
    cmap : str, optional
        Colormap. Defaults to a diverging map for signed matrices and a sequential one otherwise.
    diverging : bool, optional
        Whether to centre the colour scale at zero. Inferred from the data when not given.
    annotate : bool, optional
        If True, write the data values in each cell.
    fmt : str, optional
        String formatting code to use when adding annotations.
    linewidths : float, optional
        Width of the lines that will divide each cell.
    cbar_kwargs : dict, optional
        Additional keyword arguments for the colorbar.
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

    Examples:
    ----------
    >>> from pysensmcda.eors import local_sensitivity, criterion_sensitivity_index
    >>> sensitivity = local_sensitivity(TOPSIS(), matrix, types, results, seed=0)
    >>> sensitivity_heatmap(sensitivity.preference_sensitivity, title="KDE mode sensitivity")
    >>> sensitivity_heatmap(criterion_sensitivity_index(sensitivity), title="CSI")
    """
    Validator.is_type_valid(sensitivity, np.ndarray, "sensitivity")
    Validator.is_type_valid(title, str, "title")
    Validator.is_type_valid(annotate, bool, "annotate")
    Validator.is_type_valid(fmt, str, "fmt")
    Validator.is_type_valid(figsize, tuple, "figsize")
    if ax is not None:
        Validator.is_type_valid(ax, plt.Axes, "ax")

    values = np.atleast_2d(np.asarray(sensitivity, dtype=float))
    m, n = values.shape

    if labels is None:
        labels = [f"$A_{{{i + 1}}}$" for i in range(m)]
    if criteria_labels is None:
        criteria_labels = [f"$C_{{{j + 1}}}$" for j in range(n)]
    Validator.is_shape_equal(len(labels), m, "labels", "alternatives")
    Validator.is_shape_equal(len(criteria_labels), n, "criteria_labels", "criteria")

    if diverging is None:
        diverging = bool(np.nanmin(values) < 0 < np.nanmax(values))
    if cmap is None:
        cmap = "RdBu_r" if diverging else "Blues"

    if ax is None:
        plt.figure(figsize=figsize)
        ax = plt.gca()

    limit = np.nanmax(np.abs(values)) if diverging else None
    sns.heatmap(
        values,
        cmap=cmap,
        annot=annotate,
        fmt=fmt,
        linewidths=linewidths,
        center=0 if diverging else None,
        vmin=-limit if diverging else None,
        vmax=limit if diverging else None,
        annot_kws={"size": ticks_labels_fontsize - 1},
        cbar_kws=cbar_kwargs or {},
        ax=ax,
    )
    ax.set_xticks(np.arange(n) + 0.5, criteria_labels, fontsize=ticks_labels_fontsize, rotation=0)
    ax.set_yticks(np.arange(m) + 0.5, labels, fontsize=ticks_labels_fontsize, rotation=0)
    ax.set_xlabel(xlabel, fontsize=label_fontsize)
    ax.set_ylabel(ylabel, fontsize=label_fontsize)
    ax.set_title(title, fontsize=title_fontsize)

    return ax
