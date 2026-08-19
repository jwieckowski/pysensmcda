# Copyright (C) 2026 Bartosz Paradowski

from dataclasses import dataclass, field

import numpy as np

from ..methods import MCDAMethod, rank_preferences, wrap_method
from ..sampling import simplex_grid, simplex_grid_size
from ..utils import memory_guard
from ..validator import Validator
from .degrees_of_confidence import degrees_of_confidence
from .kde_modes import kde_modes

__all__ = ["EORSResults", "eors"]


@dataclass
class EORSResults:
    """Class for keeping EORS results.

    Attributes:
    ------------
    preference: ndarray
        Representative preference values with shape `(m,)`.
    ranking: ndarray
        Ranking induced by `preference`, with `1` denoting the best alternative.
    modes: ndarray
        Raw KDE modes with shape `(m,)`, before tie-breaking adjustments.
    doc_single: ndarray
        Single degrees of confidence with shape `(m,)`.
    doc_cross: ndarray
        Cross degrees of confidence with shape `(m,)`.
    doc_aggregate: ndarray
        Aggregated degrees of confidence with shape `(m,)`.
    weights: ndarray
        Evaluated weight vectors with shape `(n_weights, n)`.
    preferences: ndarray
        Preference values with shape `(n_weights, m)`.
    rankings: ndarray
        `(n_weights, m)` ranking induced by each weight vector separately, 1 being the best. This
        is the input every metric in `pysensmcda.robustness` expects, so stability coefficients and
        decision entropy can be computed directly from an EORS run.
    cri_indices: list[ndarray]
        Indices of weight vectors within each alternative's confidence range
        interval.
    kdes: list
        Fitted `gaussian_kde` instances for preference distributions.
    cri: float
        Confidence range interval width.
    """

    preference: np.ndarray
    ranking: np.ndarray
    modes: np.ndarray
    doc_single: np.ndarray
    doc_cross: np.ndarray
    doc_aggregate: np.ndarray
    weights: np.ndarray = field(repr=False)
    preferences: np.ndarray = field(repr=False)
    rankings: np.ndarray = field(repr=False)
    cri_indices: list = field(repr=False)
    kdes: list = field(repr=False)
    cri: float = 0.1


def _break_ties(mode: float, left: int, inside: int, right: int, cri: float) -> float:
    """Nudge the mode towards the heavier tail, proportionally to how lopsided it is."""
    del inside
    total = left + right
    if total == 0 or left == right:
        return mode
    direction = 1.0 if right > left else -1.0
    force = max(left, right) / total
    return mode + direction * (cri / 2) * force


@memory_guard
def eors(
    method: MCDAMethod,
    matrix: np.ndarray,
    types: np.ndarray,
    weights: np.ndarray | None = None,
    step: float = 0.05,
    exclude_zero_weights: bool = True,
    cri: float = 0.1,
    alpha: float = 0.5,
    break_ties: bool = False,
    bw_method: str | float | None = "scott",
    mode_search: str = "grid",
    reverse_ranking: bool | None = None,
    max_points: int | None = 5_000_000,
) -> EORSResults:
    """Perform Exhaustive Objective Ranking Solution (EORS) analysis.

    Evaluates alternatives over a set of weight vectors and derives representative
    preference values, rankings, and degrees of confidence. If `weights` is not
    provided, evaluates an exhaustive simplex grid generated from `step`.

    Parameters:
    ------------
    method: MCDAMethod
        Callable following the `method(matrix, weights, types) -> preferences` convention.
    matrix: ndarray
        Decision matrix with shape `(m, n)`, where rows represent alternatives and
        columns represent criteria.
    types: ndarray
        Criterion types with shape `(n,)`: `1` for profit and `-1` for cost.
    weights: ndarray or None, optional, default=None
        Weight vectors with shape `(n_weights, n)`. If `None`, generates a simplex
        grid using `step`.
    step: float, optional, default=0.05
        Resolution of the simplex grid generated when `weights` is `None`.
    exclude_zero_weights: bool, optional, default=True
        Whether to exclude grid vectors containing zero criterion weights.
    cri: float, optional, default=0.1
        Width of the confidence range interval; see `pysensmcda.eors.degrees_of_confidence`.
    alpha: float, optional, default=0.5
        Weight of the single perspective in the aggregated degree of confidence.
    break_ties: bool, optional, default=False
        Whether to adjust representative preferences to break ties between equal
        KDE modes (should not happen, it was necessary for histogram based EROS which
        is not supported by this library as it is inferior).
    bw_method: str, float or None, optional, default='scott'
        Bandwidth selection method for kernel density estimation.
    mode_search: str, optional, default='grid'
        `'grid'` or `'local'`; see `pysensmcda.eors.kde_modes`.
    reverse_ranking: bool or None, optional, default=None
        Explicit ranking direction; `None` reads it from the method.
    max_points: int or None, optional, default=5000000
        Guard against building an intractable grid.

    Returns:
    ---------
    results: EORSResults
        EORS results containing representative preferences, rankings, degrees of
        confidence, evaluated weights, and preference values.

    Example:
    ---------
    >>> import numpy as np
    >>> from pymcdm.methods import TOPSIS
    >>> from pysensmcda.eors import eors
    >>>
    >>> matrix = np.random.random((6, 5))
    >>> results = eors(TOPSIS(), matrix, np.ones(5), step=0.05)
    >>> print(results.preference.round(4))
    >>> print(results.ranking)
    >>> print(results.doc_aggregate.round(3))
    >>>
    >>> # every robustness metric reads the per-weight rankings directly
    >>> from pysensmcda.robustness import rs_coefficient
    >>> print(rs_coefficient(results.rankings).round(3))
    """
    Validator.is_callable(method, "method")
    Validator.is_type_valid(matrix, np.ndarray, "matrix")
    Validator.is_type_valid(types, np.ndarray, "types")
    Validator.is_in_list(types, [-1, 1], "types")
    Validator.is_positive_value(cri, var_name="cri")
    Validator.is_in_range(alpha, 0, 1, "alpha")
    Validator.is_type_valid(break_ties, bool, "break_ties")
    Validator.is_type_valid(exclude_zero_weights, bool, "exclude_zero_weights")

    m, n = matrix.shape
    Validator.is_shape_equal(n, types.shape[0], "criteria in matrix", "types")

    if weights is None:
        grid = simplex_grid(n, step, max_points=max_points)
        if exclude_zero_weights:
            grid = grid[np.all(grid > 0, axis=1)]
            if not len(grid):
                raise ValueError(
                    f"No grid vector with all-positive weights exists for {n} criteria at "
                    f"step={step}; the grid has {simplex_grid_size(n, step)} points, all of which "
                    "put a zero on some criterion. Use a finer step or exclude_zero_weights=False."
                )
    else:
        Validator.is_type_valid(weights, np.ndarray, "weights")
        grid = np.atleast_2d(np.asarray(weights, dtype=float))
        Validator.is_shape_equal(grid.shape[1], n, "weights columns", "criteria")

    wrapped = wrap_method(method, reverse_ranking=reverse_ranking)
    preferences = np.array([wrapped(matrix, weight, types) for weight in grid])

    modes, kdes = kde_modes(preferences, bw_method=bw_method, mode_search=mode_search)
    single, cross, aggregate = degrees_of_confidence(preferences, modes, cri=cri, alpha=alpha)

    lower, upper = modes - cri / 2, modes + cri / 2
    cri_indices = [np.flatnonzero((preferences[:, i] >= lower[i]) & (preferences[:, i] <= upper[i])) for i in range(m)]

    representative = modes.copy()
    if break_ties:
        for i in range(m):
            column = preferences[:, i]
            representative[i] = _break_ties(
                modes[i],
                int(np.sum(column < lower[i])),
                len(cri_indices[i]),
                int(np.sum(column > upper[i])),
                cri,
            )

    return EORSResults(
        preference=representative,
        ranking=rank_preferences(representative, wrapped.reverse_ranking),
        modes=modes,
        doc_single=single,
        doc_cross=cross,
        doc_aggregate=aggregate,
        weights=grid,
        preferences=preferences,
        rankings=rank_preferences(preferences, wrapped.reverse_ranking),
        cri_indices=cri_indices,
        kdes=kdes,
        cri=cri,
    )
