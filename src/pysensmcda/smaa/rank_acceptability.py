# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator
from .results import SimulationResult

__all__ = ["rank_acceptability"]


def rank_acceptability(result: SimulationResult, standard_error: bool = False):
    """Compute SMAA-2 rank acceptability indices.

    `b_i^r` is the estimated probability that alternative `i` receives rank `r`.
    The first column is the standard acceptability index. High values on the best
    ranks mark strong candidates; alternatives with a large acceptability on the
    worst ranks should be avoided in a compromise.

    Parameters:
    ------------
    result: SimulationResult
        Result returned by `pysensmcda.smaa.simulate`.
    standard_error: bool, optional, default=False
        If `True`, also return Monte Carlo standard errors.

    Returns:
    ---------
    ndarray or tuple[ndarray, ndarray]
        Rank acceptability matrix with shape `(m, m)`, optionally followed by its
        standard-error matrix.

    Notes:
    -------
    Without ties the matrix is doubly stochastic: rows sum to 1 because each alternative gets
    exactly one rank per iteration, and columns sum to 1 because each rank is taken exactly
    once. Ties break the column property, since tied alternatives share the better position
    and leave the following one empty; `result.n_ties` reports how often this happened.

    Example:
    ---------
    >>> b = rank_acceptability(result)
    >>> b.sum(axis=1).round(6)
    """
    Validator.is_type_valid(result, SimulationResult, "result")
    Validator.is_type_valid(standard_error, bool, "standard_error")

    indices = result.rank_acceptability()
    if not standard_error:
        return indices
    return indices, np.sqrt(indices * (1 - indices) / result.n_samples)
