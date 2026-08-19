# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["entropy_choice"]


def entropy_choice(rankings: np.ndarray, p0: float = 1.0, normalise: bool = False) -> float:
    """Compute decision entropy from first-rank acceptabilities.

    Returns the Shannon entropy of the distribution of first-ranked alternatives.
    Lower values indicate a more decisive outcome; the maximum is `log2(m)` when
    all `m` alternatives are equally likely to rank first. Useful as a robustness metric
    and for deciding whether eliciting more preference information is worth the effort.

    Parameters:
    ------------
    rankings: ndarray
        Array of rankings with shape `(n_rankings, m)`, one row per ranking and one column per alternative.
    p0: float, optional, default=1.0
        Scaling factor for outcome probabilities.

    Returns:
    ---------
    float
        Decision entropy in bits.

    Example:
    ---------
    >>> rankings = np.array([[1, 2, 3], [1, 3, 2], [1, 2, 3], [1, 3, 2]])
    >>> round(entropy_choice(rankings), 3)
    0.0
    """
    Validator.is_type_valid(rankings, np.ndarray, "rankings")
    Validator.is_in_range(p0, 0, 1, "p0")
    Validator.is_type_valid(normalise, bool, "normalise")

    values = np.atleast_2d(np.asarray(rankings, dtype=float))
    probabilities = (values == 1).mean(axis=0) * p0
    probabilities = probabilities[probabilities > 0]
    entropy = float(-np.sum(probabilities * np.log2(probabilities))) + 0.0

    if not normalise:
        return entropy
    maximum = np.log2(values.shape[1])
    return entropy / maximum if maximum > 0 else 0.0
