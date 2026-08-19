# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator
from .results import SimulationResult

__all__ = ["central_weights"]


def central_weights(result: SimulationResult, standard_error: bool = False):
    """Compute SMAA-2 central weight vectors.

    Each vector is the mean of weights from iterations where an alternative ranks
    first. It describes the preferences that support that alternative.

    Parameters:
    ------------
    result: SimulationResult
        Outcome of `pysensmcda.smaa.simulate`.
    standard_error: bool, optional, default=False
        When `True`, also return the Monte Carlo standard error of each component. Requires
        `store='full'`.

    Returns:
    ---------
    ndarray or tuple[ndarray, ndarray]
        Central weight vectors with shape `(m, n)`, optionally followed by their
        standard errors. Alternatives that never rank first receive `NaN` values.

    Notes:
    -------
    The effective sample size for an alternative is its first-rank acceptability
    times the number of iterations. Central weights are defined for first-rank
    outcomes; use `central_kbr_weights` for cumulative top-`k` ranks.

    Central weights are only meaningful for the first rank, or cumulatively for the `k` best
    ranks (`central_kbr_weights`). The favourable weight sets of individual ranks beyond the
    first are typically disjoint, so their centre of gravity need not even lie inside them;
    Lahdelma and Salminen (2001) explicitly reject that generalisation. There is deliberately
    no `rank` parameter here.

    Example:
    ---------
    >>> central_weights(result).round(3)
    """
    Validator.is_type_valid(result, SimulationResult, "result")
    Validator.is_type_valid(standard_error, bool, "standard_error")

    counts = result.rank_counts[:, 0]
    weights = np.full_like(result.first_rank_weight_sums, np.nan, dtype=float)
    supported = counts > 0
    weights[supported] = result.first_rank_weight_sums[supported] / counts[supported, None]
    if not standard_error:
        return weights

    rankings = result.require_history("central_weights(standard_error=True)")
    errors = np.full_like(weights, np.nan)
    for i in range(result.n_alternatives):
        favourable = result.weights[rankings[:, i] == 1]
        if len(favourable) > 1:
            errors[i] = favourable.std(axis=0, ddof=1) / np.sqrt(len(favourable))
    return weights, errors
