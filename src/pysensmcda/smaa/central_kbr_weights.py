# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator
from .results import SimulationResult

__all__ = ["central_kbr_weights"]


def central_kbr_weights(result: SimulationResult, k: int = 1) -> np.ndarray:
    """Compute central weight vectors for top-`k` rankings.

    Each vector is the mean of sampled weights for iterations where an alternative
    ranks among the `k` best positions. For `k=1`, this is equivalent to
    `central_weights`.

    Parameters:
    ------------
    result: SimulationResult
        Outcome of `pysensmcda.smaa.simulate`, produced with `store='full'`.
    k: int, optional, default=1
        Number of best ranks to accumulate.

    Returns:
    ---------
    ndarray
        Central top-`k` weight vectors with shape `(m, n)`. Alternatives that
        never reach the top `k` ranks receive `NaN` values.

    Example:
    ---------
    >>> central_kbr_weights(result, k=3).round(3)
    """
    Validator.is_type_valid(result, SimulationResult, "result")
    Validator.is_type_valid(k, (int, np.integer), "k")

    rankings = result.require_history("central_kbr_weights")
    Validator.is_in_range(k, 1, result.n_alternatives, "k")

    weights = np.full((result.n_alternatives, result.n_criteria), np.nan)
    for i in range(result.n_alternatives):
        mask = rankings[:, i] <= k
        if mask.any():
            weights[i] = result.weights[mask].mean(axis=0)
    return weights
