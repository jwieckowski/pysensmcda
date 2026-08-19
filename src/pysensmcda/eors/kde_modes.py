# Copyright (C) 2026 Bartosz Paradowski

import numpy as np
from scipy.optimize import minimize
from scipy.stats import gaussian_kde

from ..validator import Validator

__all__ = ["kde_modes"]


def kde_modes(
    preferences: np.ndarray,
    bw_method: str | float | None = "scott",
    mode_search: str = "grid",
    grid_size: int = 2000,
    refine: bool = True,
) -> tuple[np.ndarray, list]:
    """Estimate modal preference values using kernel density estimation.

    Fits a Gaussian kernel density estimate to the preference values of each
    alternative and returns the mode of each fitted density.

    Parameters:
    ------------
    preferences: ndarray
        Preference values with shape `(n_weights, m)`, where rows represent weight
        vectors and columns represent alternatives.
    bw_method: str, float or None, optional, default='scott'
        Bandwidth selection passed to `scipy.stats.gaussian_kde`.
    mode_search: str, optional, default='grid'
        Mode search method. `'grid'` searches a dense grid over the observed range;
        `'local'` optimizes the density from the mean preference value.
    grid_size: int, optional, default=2000
        Number of grid points used by the grid search and for the initial point
        when refinement is enabled.
    refine: bool, optional, default=True
        Whether to refine the grid maximum with a local optimizer.

    Returns:
    ---------
    tuple[ndarray, list]
        Modal preference values with shape `(m,)` and fitted `gaussian_kde`
        instances for each alternative.

    Notes:
    -------
    `'local'` may return a local rather than global mode for multimodal densities.

    Example:
    ---------
    >>> modes, kdes = kde_modes(preferences)
    >>> x = np.linspace(0, 1, 200)
    >>> plt.plot(x, kdes[0](x))
    """
    Validator.is_type_valid(preferences, np.ndarray, "preferences")
    Validator.is_in_list(mode_search, ["grid", "local"], "mode_search")
    Validator.is_type_valid(grid_size, (int, np.integer), "grid_size")
    Validator.is_positive_value(grid_size, var_name="grid_size")
    Validator.is_type_valid(refine, bool, "refine")

    values = np.atleast_2d(np.asarray(preferences, dtype=float))
    if values.ndim != 2:
        raise ValueError(f"preferences should be 2D of shape (n_weights, m), got {values.ndim}D")

    modes = np.empty(values.shape[1])
    kdes = []
    for i in range(values.shape[1]):
        column = values[:, i]
        if np.ptp(column) < 1e-12:  # constant preference: KDE is undefined, the mode is the value
            modes[i] = column[0]
            kdes.append(None)
            continue

        kde = gaussian_kde(column, bw_method=bw_method)
        kdes.append(kde)

        def negative_density(x, density=kde):
            return -density.evaluate(x)

        if mode_search == "local":
            modes[i] = minimize(negative_density, x0=np.mean(column)).x[0]
            continue

        grid = np.linspace(column.min(), column.max(), grid_size)
        best = grid[np.argmax(kde(grid))]
        if refine:
            spacing = grid[1] - grid[0]
            polished = minimize(negative_density, x0=best, bounds=[(best - spacing, best + spacing)])
            best = float(polished.x[0]) if polished.success else best
        modes[i] = best

    return modes, kdes
