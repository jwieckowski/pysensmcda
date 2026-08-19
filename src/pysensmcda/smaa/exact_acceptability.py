# Copyright (C) 2026 Bartosz Paradowski

from dataclasses import dataclass

import numpy as np

from ..utils import memory_guard
from ..validator import Validator
from ._polytope import (
    favourable_system,
    polytope_measure,
    scale_utilities,
    simplex_volume,
    to_weight_space,
    weight_space_basis,
)
from .exact_weight_bounds import exact_weight_bounds

__all__ = ["ExactAcceptabilityResults", "exact_acceptability"]


@dataclass
class ExactAcceptabilityResults:
    """Class for keeping exact SMAA results.

    Attributes:
    ------------
    acceptability: ndarray
        Exact acceptability indices with shape `(m,)`.
    central_weights: ndarray
        Centroids of favourable weight polytopes with shape `(m, n)`.
    weight_min: ndarray
        Lower bounds of favourable weights with shape `(m, n)`.
    weight_max: ndarray
        Upper bounds of favourable weights with shape `(m, n)`.
    efficient: ndarray
        Boolean mask identifying nondominated alternatives.
    polytope_dimension: ndarray
        Affine dimension of each favourable polytope; `-1` for empty polytopes.
        Dimensions below `n - 1` have zero acceptability.
    """

    acceptability: np.ndarray
    central_weights: np.ndarray
    weight_min: np.ndarray
    weight_max: np.ndarray
    efficient: np.ndarray
    polytope_dimension: np.ndarray


@memory_guard
def exact_acceptability(
    matrix: np.ndarray,
    types: np.ndarray,
    constraints: tuple[np.ndarray, np.ndarray] | None = None,
    scaling: str = "minmax",
    weight_bounds: bool = True,
    max_combinations: int = 200_000,
) -> ExactAcceptabilityResults:
    """Compute exact SMAA acceptability for additive models.

    Calculates acceptability indices and central weights from favourable-weight
    polytopes, without Monte Carlo sampling. Acceptability is the favourable
    polytope volume relative to the feasible weight space.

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
    weight_bounds: bool, optional, default=True
        Whether to compute favourable weight bounds.
    max_combinations: int, optional, default=200000
        Maximum number of combinations considered during vertex enumeration.

    Returns:
    ---------
    results: ExactAcceptabilityResults
        Exact acceptabilities, central weights, bounds, efficiency flags, and
        favourable-polytope dimensions.

    Notes:
    -------
    This method requires deterministic criteria and an additive value model.
    Computational cost grows rapidly with the number of criteria; use `simulate`
    for larger problems or non-additive methods.

    Example:
    ---------
    >>> import numpy as np
    >>> from pysensmcda.smaa import exact_acceptability
    >>>
    >>> matrix = np.array([
    ...     [5.0, -1.5, 15.0, 4.0],
    ...     [2.5, -3.8, 25.0, 2.5],
    ...     [3.0, -2.8, 10.0, 2.8],
    ...     [2.0, -6.7, 0.0, 1.0],
    ...     [4.0, -3.4, 30.0, 3.5],
    ... ])
    >>> results = exact_acceptability(matrix, np.ones(4))
    >>> print(results.acceptability.round(3))
    >>> print(results.efficient)
    """
    Validator.is_type_valid(matrix, np.ndarray, "matrix")
    Validator.is_type_valid(types, np.ndarray, "types")
    Validator.is_in_list(types, [-1, 1], "types")
    Validator.is_in_list(scaling, ["minmax", "none"], "scaling")
    Validator.is_type_valid(weight_bounds, bool, "weight_bounds")

    utilities = scale_utilities(matrix, types) if scaling == "minmax" else np.asarray(matrix, dtype=float)
    m, n = utilities.shape
    Validator.is_shape_equal(n, types.shape[0], "criteria in matrix", "types")
    if n < 2:
        raise ValueError("the exact route needs at least two criteria")

    origin, basis = weight_space_basis(n)

    if constraints is None:
        total_volume = simplex_volume(n)
    else:
        feasible_A, feasible_b = favourable_system(utilities, None, origin, basis, constraints)
        total_volume, _, _ = polytope_measure(feasible_A, feasible_b, max_combinations)
    if total_volume <= 0:
        raise ValueError("the feasible weight space is empty or has zero volume; check the constraints")

    acceptability = np.zeros(m)
    central = np.full((m, n), np.nan)
    dimensions = np.full(m, -1, dtype=int)

    for i in range(m):
        A, b = favourable_system(utilities, i, origin, basis, constraints)
        volume, centroid, dimension = polytope_measure(A, b, max_combinations)
        acceptability[i] = volume / total_volume
        dimensions[i] = dimension
        if centroid is not None:
            central[i] = np.clip(to_weight_space(centroid, origin, basis)[0], 0.0, None)

    if weight_bounds:
        lower, upper = exact_weight_bounds(matrix, types, constraints, scaling)
    else:
        lower = upper = np.full((m, n), np.nan)

    return ExactAcceptabilityResults(
        acceptability=acceptability,
        central_weights=central,
        weight_min=lower,
        weight_max=upper,
        efficient=dimensions >= 0,
        polytope_dimension=dimensions,
    )
