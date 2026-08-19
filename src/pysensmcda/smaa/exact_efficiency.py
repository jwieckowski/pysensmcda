# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator
from ._polytope import favourable_system, interior_point, scale_utilities, weight_space_basis

__all__ = ["exact_efficiency"]


def exact_efficiency(
    matrix: np.ndarray,
    types: np.ndarray,
    constraints: tuple[np.ndarray, np.ndarray] | None = None,
    scaling: str = "minmax",
) -> np.ndarray:
    """Identify alternatives that can rank first for some feasible weights vector.

    Uses linear-programming feasibility to test whether each alternative can be
    optimal under an additive value model. Alternatives with no feasible favourable
    weight vector are dominated.

    Parameters:
    ------------
    matrix: ndarray
        Decision matrix with alternatives in rows and criteria in columns.
    types: ndarray
        Criterion types: `1` for profit and `-1` for cost.
    constraints: tuple[ndarray, ndarray] or None, optional, default=None
        Linear weight constraints `(A, b)` defining `A @ w <= b`.
    scaling: str, optional, default='minmax'
        Criterion scaling. `'minmax'` maps values to partial utilities; `'none'`
        assumes the matrix already contains utilities.

    Returns:
    ---------
    ndarray
        Boolean array with shape `(m,)`, where `True` indicates an alternative
        can rank first for at least one feasible weight vector.

    Notes:
    -------
    Applies to the additive model with deterministic criteria values. Under uncertainty a
    dominated alternative may still win for some realisations of the criteria, which is why
    the stochastic analysis keeps such alternatives in the picture.

    Example:
    ---------
    >>> matrix = np.array([[5.0, -1.5], [2.0, -6.7], [3.0, -2.8]])
    >>> exact_efficiency(matrix, np.ones(2))
    array([ True, False, False])
    """
    Validator.is_type_valid(matrix, np.ndarray, "matrix")
    Validator.is_type_valid(types, np.ndarray, "types")
    Validator.is_in_list(types, [-1, 1], "types")
    Validator.is_in_list(scaling, ["minmax", "none"], "scaling")

    utilities = scale_utilities(matrix, types) if scaling == "minmax" else np.asarray(matrix, dtype=float)
    origin, basis = weight_space_basis(utilities.shape[1])

    efficient = np.zeros(utilities.shape[0], dtype=bool)
    for i in range(utilities.shape[0]):
        A, b = favourable_system(utilities, i, origin, basis, constraints)
        centre, _ = interior_point(A, b)
        efficient[i] = centre is not None
    return efficient
