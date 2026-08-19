# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["pairwise_winning_indices"]


def pairwise_winning_indices(rankings: np.ndarray) -> np.ndarray:
    """Compute pairwise winning indices.

    Entry `[i, k]` is the share of iterations where alternative `i` ranks strictly
    ahead of alternative `k`. Diagonal entries are zero.

    Parameters:
    ------------
    rankings: ndarray
        Array of rankings with shape `(n_rankings, m)`, one row per ranking and one column per alternative.

    Returns:
    ---------
    ndarray
        Pairwise winning matrix with shape `(m, m)`.

    Notes:
    -------
    Tied rankings count for neither alternative, so `c[i, k] + c[k, i]` can be less than one.

    Example:
    ---------
    >>> rankings = np.array([[1, 2, 3], [2, 1, 3], [1, 3, 2]])
    >>> pairwise_winning_indices(rankings).round(2)
    array([[0.  , 0.67, 1.  ],
           [0.33, 0.  , 0.67],
           [0.  , 0.33, 0.  ]])
    """
    Validator.is_type_valid(rankings, np.ndarray, "rankings")

    values = np.atleast_2d(np.asarray(rankings, dtype=float))
    if values.ndim != 2:
        raise ValueError(f"rankings should be 2D of shape (n_rankings, m), got {values.ndim}D")

    wins = values[:, :, None] < values[:, None, :]
    return wins.mean(axis=0)
