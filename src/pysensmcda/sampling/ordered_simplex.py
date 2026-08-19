# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator
from .uniform_simplex import uniform_simplex

__all__ = ["ordered_simplex"]


def ordered_simplex(
    n: int,
    num_samples: int = 1000,
    order: np.ndarray | None = None,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Sample weights uniformly from an ordered simplex.

    Generates normalized weight vectors that follow a specified criterion-importance order.

    Parameters:
    ------------
    n: int
        Number of criteria.
    num_samples: int, optional, default=1000
        Number of weight vectors to generate.
    order: ndarray or None, optional, default=None
        Criteria indices from most to least important. `None` means `[0, 1, ..., n-1]`,
        i.e. `w_1 >= w_2 >= ... >= w_n`.
    seed: int, Generator or None, optional, default=None
        Seed or generator for reproducibility.

    Returns:
    ---------
    ndarray
        Weight vectors with shape `(num_samples, n)` that sum to one and satisfy the
        specified order.

    Example:
    ---------
    >>> weights = ordered_simplex(3, num_samples=100, order=np.array([2, 0, 1]), seed=1)
    >>> bool(np.all(weights[:, 2] >= weights[:, 0]) and np.all(weights[:, 0] >= weights[:, 1]))
    True
    """
    Validator.is_type_valid(n, (int, np.integer), "n")
    Validator.is_type_valid(num_samples, (int, np.integer), "num_samples")

    descending = np.sort(uniform_simplex(n, num_samples, seed), axis=1)[:, ::-1]
    if order is None:
        return np.ascontiguousarray(descending)

    Validator.is_type_valid(order, np.ndarray, "order")
    Validator.are_indexes_valid(order, n, "order")
    if len(np.unique(order)) != n:
        raise ValueError(f"order should be a permutation of all {n} criteria indices")

    weights = np.empty_like(descending)
    weights[:, order] = descending
    return weights
