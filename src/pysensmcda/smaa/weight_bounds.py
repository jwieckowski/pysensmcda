# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator
from .results import SimulationResult

__all__ = ["weight_bounds"]


def weight_bounds(
    result: SimulationResult,
    k: int = 1,
    quantile: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sampled weight ranges for top-`k` rankings.

    For each alternative, returns the minimum and maximum sampled weights among
    iterations where it ranks within the `k` best positions. A criterion whose lower bound is well
    above zero is one the alternative genuinely depends on, whereas a range spanning the whole
    `[0, 1]` interval means that criterion alone never decides the outcome.

    Parameters:
    ------------
    result: SimulationResult
        Result returned by `simulate` with `store='full'`.
    k: int, optional, default=1
        Number of accepted top ranks.
    quantile: float or None, optional, default=None
        If provided, use the `quantile` and `1 - quantile` empirical quantiles
        instead of observed minimum and maximum values. Recommended whenever
        the ranges are compared across alternatives (see Notes).

    Returns:
    ---------
    tuple[ndarray, ndarray]
        `(w_min, w_max)`, both `(m, n)`. Rows of alternatives that never reached the `k` best
        ranks are `NaN`.

    Notes:
    -------
    Observed extrema depend on the number of favourable samples and can understate
    the true range. Use `quantile` for more stable comparisons, or
    `exact_weight_bounds` for exact bounds when applicable.

    Example:
    ---------
    >>> w_min, w_max = weight_bounds(result)
    >>> (w_max - w_min).round(2)  # width of the favourable range per criterion
    """
    Validator.is_type_valid(result, SimulationResult, "result")
    Validator.is_type_valid(k, (int, np.integer), "k")
    if quantile is not None:
        Validator.is_in_range(quantile, 0, 0.5, "quantile")

    rankings = result.require_history("weight_bounds")
    Validator.is_in_range(k, 1, result.n_alternatives, "k")

    lower = np.full((result.n_alternatives, result.n_criteria), np.nan)
    upper = np.full((result.n_alternatives, result.n_criteria), np.nan)
    for i in range(result.n_alternatives):
        favourable = result.weights[rankings[:, i] <= k]
        if not len(favourable):
            continue
        if quantile is None:
            lower[i], upper[i] = favourable.min(axis=0), favourable.max(axis=0)
        else:
            lower[i] = np.quantile(favourable, quantile, axis=0)
            upper[i] = np.quantile(favourable, 1 - quantile, axis=0)
    return lower, upper
