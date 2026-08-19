# Copyright (C) 2026 Bartosz Paradowski

from itertools import pairwise

import numpy as np

from ..validator import Validator

__all__ = ["weight_constraints"]


def weight_constraints(
    n: int,
    order: list | np.ndarray | None = None,
    bounds: dict | None = None,
    tradeoffs: dict | None = None,
    linear: tuple | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build linear weight constraints from preference information.

    Combines ordered importance, weight bounds, trade-off ratios, and arbitrary
    linear constraints into the form `A @ w <= b`. Non-negativity and
    normalization are handled by the sampling method.

    Parameters:
    ------------
    n: int
        Number of criteria.
    order: list, ndarray or None, optional, default=None
        Criterion indices from most to least important.
    bounds: dict or None, optional, default=None
        Mapping of criterion indices to `(min, max)` weight bounds.
    tradeoffs: dict or None, optional, default=None
        Mapping of `(j, k)` pairs to `(min, max)` bounds for `w_j / w_k`.
    linear: tuple or None, optional, default=None
        Additional constraints as an `(A, b)` pair.

    Returns:
    ---------
    tuple[ndarray, ndarray]
        Constraint matrix `A` and vector `b` for `A @ w <= b`.

    Example:
    ---------
    >>> A, b = weight_constraints(3, order=[0, 1, 2], bounds={0: (0.2, None)},
    ...                           tradeoffs={(0, 2): (2.0, None)})
    >>> A.shape
    (4, 3)
    """
    Validator.is_type_valid(n, (int, np.integer), "n")
    Validator.is_positive_value(n, var_name="n")

    rows: list[np.ndarray] = []
    rhs: list[float] = []

    if order is not None:
        indices = np.asarray(order, dtype=int)
        Validator.are_indexes_valid(indices, n, "order")
        if len(np.unique(indices)) != len(indices):
            raise ValueError("order should not repeat criteria indices")
        for better, worse in pairwise(indices):
            row = np.zeros(n)
            row[worse], row[better] = 1.0, -1.0  # w_worse - w_better <= 0
            rows.append(row)
            rhs.append(0.0)

    if bounds is not None:
        Validator.is_type_valid(bounds, dict, "bounds")
        for criterion, (low, high) in bounds.items():
            Validator.are_indexes_valid(np.array([criterion]), n, "bounds keys")
            if low is not None:
                row = np.zeros(n)
                row[criterion] = -1.0
                rows.append(row)
                rhs.append(-float(low))
            if high is not None:
                row = np.zeros(n)
                row[criterion] = 1.0
                rows.append(row)
                rhs.append(float(high))

    if tradeoffs is not None:
        Validator.is_type_valid(tradeoffs, dict, "tradeoffs")
        for (numerator, denominator), (low, high) in tradeoffs.items():
            Validator.are_indexes_valid(np.array([numerator, denominator]), n, "tradeoffs keys")
            if high is not None:  # w_j / w_k <= high  ->  w_j - high * w_k <= 0
                row = np.zeros(n)
                row[numerator], row[denominator] = 1.0, -float(high)
                rows.append(row)
                rhs.append(0.0)
            if low is not None:  # w_j / w_k >= low   ->  low * w_k - w_j <= 0
                row = np.zeros(n)
                row[denominator], row[numerator] = float(low), -1.0
                rows.append(row)
                rhs.append(0.0)

    if linear is not None:
        extra_A, extra_b = linear
        extra_A = np.atleast_2d(np.asarray(extra_A, dtype=float))
        extra_b = np.atleast_1d(np.asarray(extra_b, dtype=float))
        Validator.is_shape_equal(extra_A.shape[1], n, "linear A columns", "criteria")
        Validator.is_shape_equal(extra_A.shape[0], extra_b.shape[0], "linear A rows", "linear b")
        rows.extend(extra_A)
        rhs.extend(extra_b)

    if not rows:
        return np.zeros((0, n)), np.zeros(0)
    return np.vstack(rows), np.asarray(rhs, dtype=float)
