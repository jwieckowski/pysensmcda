# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["metaweights"]


def metaweights(m: int, kind: str = "centroid") -> np.ndarray:
    """Metaweights `alpha^r` used to aggregate rank acceptabilities into a single index.

    Comparing alternatives by their whole rank acceptability profile is itself a multicriteria
    problem, but one where a complete priority order is justified: the first rank matters at
    least as much as the second, and so on. Metaweights are therefore required to be
    non-negative, non-increasing, and normalised by `alpha^1 = 1`, so that the best attainable
    holistic acceptability equals one.

    Parameters:
    ------------
    m: int
        Number of ranks, i.e. number of alternatives.
    kind: str, optional, default='centroid'
        - `'centroid'`: Ordered-simplex centroid weights, normalized by `alpha_1`.
        - `'linear'`: Linearly decreasing weights.
        - `'inverse'`: Weights proportional to inverse rank.
        - `'elitist'`: Weight only for first rank.

    Returns:
    ---------
    ndarray
        Metaweights with shape `(m,)`.

    Notes:
    -------
    Weights are normalized by the first weight, not by their sum.

    Example:
    ---------
    >>> metaweights(4).round(3)
    array([1.  , 0.52, 0.28, 0.12])
    >>> metaweights(4, 'elitist')
    array([1., 0., 0., 0.])
    """
    Validator.is_type_valid(m, (int, np.integer), "m")
    Validator.is_positive_value(m, var_name="m")
    Validator.is_in_list(kind, ["centroid", "linear", "inverse", "elitist"], "kind")

    ranks = np.arange(1, m + 1)
    if kind == "elitist":
        alpha = np.zeros(m)
        alpha[0] = 1.0
        return alpha
    if kind == "inverse":
        return 1.0 / ranks
    if kind == "linear":
        if m == 1:
            return np.ones(1)
        return (m - ranks) / (m - 1)

    tail = np.cumsum(1.0 / ranks[::-1])[::-1]  # sum(1/i for i in r..m)
    return tail / tail[0]
