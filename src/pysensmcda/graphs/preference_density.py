# Copyright (C) 2026 Bartosz Paradowski

import matplotlib.pyplot as plt
import numpy as np

from ..validator import Validator

__all__ = ["preference_density"]


def preference_density(
    preferences: np.ndarray,
    kdes: list,
    representative: np.ndarray | None = None,
    title: str = "",
    xlabel: str = "Preference value",
    ylabel: str = "Count",
    labels: list | None = None,
    ncols: int | None = None,
    bin_width: float = 0.1,
    grid_points: int = 200,
    color: str = "#3b6ea5",
    share_axes: bool = True,
    figsize: tuple = (10, 6),
    label_fontsize: int = 10,
    title_fontsize: int = 12,
    ticks_labels_fontsize: int = 9,
    axes: np.ndarray = None,
) -> np.ndarray:
    """
    Plot preference-value density estimates for each alternative.

    Creates one panel per alternative and plots its KDE over the explored weight
    space. Optionally marks representative preference values with dashed lines.

    Parameters:
    ------------
    preferences : np.ndarray
        Preference values with shape `(n_weights, m)`, for example `EORSResults.preferences`.
    kdes : list
        Fitted density estimates, one per alternative. Entries may be `None` for
        alternatives with constant preference values.
    representative : np.ndarray, optional
        Representative preference values with shape `(m,)` shown as dashed lines.
    title : str, optional
        Figure title.
    xlabel : str, optional
        Shared x-axis label.
    ylabel : str, optional
        Shared y-axis label.
    labels : list, optional
        Names of the alternatives. Defaults to $A_1$, $A_2$, ...
    ncols : int, optional
        Number of panel columns. Defaults to a roughly square layout.
    bin_width : float, optional
        Width used to rescale density values to counts.
    grid_points : int, optional
        Number of points used to evaluate each density estimate.
    color : str, optional
        Colour of the density curves.
    share_axes : bool, optional
        Share the x and y axes across panels, which makes the shapes directly comparable.
    figsize : tuple, optional
        Figure size in inches as `(width, height)`.
    label_fontsize : int, optional
        Font size for axis labels.
    title_fontsize : int, optional
        Font size for the title.
    ticks_labels_fontsize : int, optional
        Font size for the xticks and yticks labels.
    axes : np.ndarray, optional
        Flat array of axes used for plotting. If `None`, creates a new figure and axes.

    Returns:
    ---------
    np.ndarray
        Array of the axes drawn on.

    Examples:
    ----------
    >>> from pysensmcda.eors import eors
    >>> results = eors(TOPSIS(), matrix, types, step=0.05)
    >>> preference_density(results.preferences, results.kdes, results.preference)
    """
    Validator.is_type_valid(preferences, np.ndarray, "preferences")
    Validator.is_type_valid(kdes, list, "kdes")
    Validator.is_type_valid(title, str, "title")
    Validator.is_positive_value(bin_width, var_name="bin_width")
    Validator.is_type_valid(grid_points, (int, np.integer), "grid_points")
    Validator.is_type_valid(figsize, tuple, "figsize")

    values = np.atleast_2d(np.asarray(preferences, dtype=float))
    m = values.shape[1]
    Validator.is_shape_equal(len(kdes), m, "kdes", "alternatives")

    if labels is None:
        labels = [f"$A_{{{i + 1}}}$" for i in range(m)]
    Validator.is_shape_equal(len(labels), m, "labels", "alternatives")

    if ncols is None:
        ncols = int(np.ceil(np.sqrt(m)))
    nrows = int(np.ceil(m / ncols))

    if axes is None:
        figure, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=share_axes, sharey=share_axes)
        axes = np.atleast_1d(axes).flatten()
    else:
        axes = np.atleast_1d(axes).flatten()
        figure = axes[0].figure
    Validator.is_shape_equal(len(axes) >= m, True, "number of axes", "alternatives")

    scaling = values.shape[0] * bin_width
    lo, hi = values.min(), values.max()
    padding = 0.02 * (hi - lo) if hi > lo else 0.1

    for i in range(m):
        panel = axes[i]
        if kdes[i] is not None:
            grid = np.linspace(lo - padding, hi + padding, grid_points)
            panel.plot(grid, kdes[i](grid) * scaling, color=color, linewidth=1.8, label="density")
        if representative is not None:
            panel.axvline(representative[i], color=color, linestyle="--", linewidth=1.4, label="representative")
        panel.set_title(labels[i], fontsize=label_fontsize)
        panel.grid(linestyle="--", alpha=0.5)
        panel.tick_params(labelsize=ticks_labels_fontsize)
        panel.set_axisbelow(True)

    for extra in range(m, len(axes)):
        axes[extra].set_visible(False)

    figure.supxlabel(xlabel, fontsize=label_fontsize)
    figure.supylabel(ylabel, fontsize=label_fontsize)
    if title:
        figure.suptitle(title, fontsize=title_fontsize)

    return axes
