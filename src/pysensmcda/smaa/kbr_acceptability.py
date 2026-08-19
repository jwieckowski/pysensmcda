# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator
from .results import SimulationResult

__all__ = ["kbr_acceptability"]


def kbr_acceptability(result: SimulationResult, k: int | None = None) -> np.ndarray:
    """Compute cumulative top-`k` rank acceptability indices.

    `a_i^k` is the probability that alternative `i` ranks among the `k` best
    positions. For `k=1`, it equals the standard acceptability index.

    Parameters:
    ------------
    result: SimulationResult
        Outcome of `pysensmcda.smaa.simulate`.
    k: int or None, optional, default=None
        Number of top ranks to include. If `None`, returns cumulative
        acceptabilities for all ranks.

    Returns:
    ---------
    ndarray
        Acceptability values with shape `(m,)` for a given `k`, or a cumulative
        matrix with shape `(m, m)`.

    Example:
    ---------
    >>> kbr_acceptability(result, k=3).round(3)
    """
    Validator.is_type_valid(result, SimulationResult, "result")

    cumulative = np.cumsum(result.rank_acceptability(), axis=1)
    if k is None:
        return cumulative

    Validator.is_type_valid(k, (int, np.integer), "k")
    Validator.is_in_range(k, 1, cumulative.shape[1], "k")
    return cumulative[:, k - 1]
