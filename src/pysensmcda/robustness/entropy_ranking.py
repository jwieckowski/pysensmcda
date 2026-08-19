# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["entropy_ranking"]


def entropy_ranking(rankings: np.ndarray, p0: float = 1.0, normalise: bool = False) -> float:
    """Compute decision entropy from complete ranking outcomes.

    Uses the Shannon entropy of sampled full rankings. Unlike choice entropy, it
    also reflects uncertainty in positions below first rank.

    Parameters:
    ------------
    rankings: ndarray
        Array of rankings with shape `(n_rankings, m)`, one row per ranking and one column per alternative.
    p0: float, optional, default=1.0
        Scaling factor for outcome probabilities.
    normalise: bool, optional, default=False
        If `True`, divide by `log2(m!)` to return a value in `[0, 1]`.

    Returns:
    ---------
    float
        Entropy in bits, or the normalised ratio.

    Notes:
    -------
    The number of possible rankings grows as `m!`. With limited samples, the result
    can underestimate entropy, especially for larger numbers of alternatives.

    Example:
    ---------
    >>>  >>> rankings = np.array([[1, 2, 3], [1, 3, 2], [1, 2, 3], [1, 3, 2]])
    >>> round(entropy_ranking(rankings), 3)
    1.0
    """
    Validator.is_type_valid(rankings, np.ndarray, "rankings")
    Validator.is_in_range(p0, 0, 1, "p0")
    Validator.is_type_valid(normalise, bool, "normalise")

    values = np.atleast_2d(np.asarray(rankings, dtype=float))
    _, counts = np.unique(values, axis=0, return_counts=True)

    probabilities = counts / values.shape[0] * p0
    probabilities = probabilities[probabilities > 0]
    entropy = float(-np.sum(probabilities * np.log2(probabilities))) + 0.0

    if not normalise:
        return entropy
    from math import factorial, log2

    maximum = log2(factorial(values.shape[1]))
    return entropy / maximum if maximum > 0 else 0.0
