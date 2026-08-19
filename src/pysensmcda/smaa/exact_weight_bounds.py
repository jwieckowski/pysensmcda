# Copyright (C) 2026 Bartosz Paradowski

import numpy as np
from scipy.optimize import linprog

from ..validator import Validator
from ._polytope import favourable_system, scale_utilities, weight_space_basis

__all__ = ["exact_weight_bounds"]


def exact_weight_bounds(
    matrix: np.ndarray,
    types: np.ndarray,
    constraints: tuple[np.ndarray, np.ndarray] | None = None,
    scaling: str = "minmax",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact weight bounds for each alternative.

    Minimizes and maximizes every criterion weight over each alternative's
    favourable polytope. Unlike sampled bounds, these values have no Monte Carlo
    error.

    Parameters:
    ------------
    matrix: ndarray
        Decision matrix with alternatives in rows and criteria in columns.
    types: ndarray
        Criteria types: `1` for profit and `-1` for cost.
    constraints: tuple[ndarray, ndarray] or None, optional, default=None
        Linear weight constraints `(A, b)` defining `A @ w <= b`.
    scaling: str, optional, default='minmax'
        Criterion scaling. See `exact_efficiency`.

    Returns:
    ---------
    tuple[ndarray, ndarray]
        Lower and upper weight bounds, each with shape `(m, n)`. Dominated
        alternatives receive `NaN` values.

    Notes:
    -------
    The function solves two linear programs per criterion and alternative.
    Coincident lower and upper bounds indicate a lower-dimensional favourable
    polytope with zero acceptability.

    Example:
    ---------
    >>> w_min, w_max = exact_weight_bounds(matrix, types)
    >>> (w_max - w_min).round(2)
    """
    Validator.is_type_valid(matrix, np.ndarray, "matrix")
    Validator.is_type_valid(types, np.ndarray, "types")
    Validator.is_in_list(scaling, ["minmax", "none"], "scaling")

    utilities = scale_utilities(matrix, types) if scaling == "minmax" else np.asarray(matrix, dtype=float)
    m, n = utilities.shape
    origin, basis = weight_space_basis(n)

    lower = np.full((m, n), np.nan)
    upper = np.full((m, n), np.nan)
    for i in range(m):
        A, b = favourable_system(utilities, i, origin, basis, constraints)
        for j in range(n):
            direction = basis[j]  # w_j = origin_j + basis[j] . y
            for sign, target in ((1.0, lower), (-1.0, upper)):
                result = linprog(sign * direction, A_ub=A, b_ub=b, bounds=[(None, None)] * A.shape[1], method="highs")
                if result.success:
                    target[i, j] = origin[j] + direction @ result.x
    return np.clip(lower, 0.0, 1.0), np.clip(upper, 0.0, 1.0)
