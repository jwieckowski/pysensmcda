# Copyright (C) 2026 Bartosz Paradowski

import warnings

import numpy as np

from ..methods import MCDAMethod, wrap_method
from ..validator import Validator

__all__ = ["confidence_factors"]


def confidence_factors(
    method: MCDAMethod,
    central_weights: np.ndarray,
    types: np.ndarray,
    matrix: np.ndarray | None = None,
    matrix_samples: np.ndarray | None = None,
    reverse_ranking: bool | None = None,
    k: int = 1,
) -> np.ndarray:
    """Compute SMAA confidence factors.

    A confidence factor is the probability that an alternative ranks among the
    top `k` positions when evaluated with its central weight vector.

    Parameters:
    ------------
    method: MCDAMethod
        MCDA method to evaluate.
    central_weights: ndarray
        Central weight vectors with shape `(m, n)`.
    types: ndarray
        Criteria types: `1` for profit and `-1` for cost.
    matrix: ndarray or None, optional, default=None
        Deterministic decision matrix. Mutually exclusive with `matrix_samples`.
    matrix_samples: ndarray or None, optional, default=None
        Sampled decision matrices with shape `(K, m, n)`.
    reverse_ranking: bool or None, optional, default=None
        Explicit ranking direction; `None` reads it from the method.
    k: int, optional, default=1
        Number of accepted top ranks.

    Returns:
    ---------
    ndarray
        Confidence factors with shape `(m,)`.

    Notes:
    -------
    With deterministic criteria values, every defined confidence factor is `1`.
    Confidence factors are informative only when criterion values are uncertain.

    Example:
    ---------
    >>> confidence_factors(TOPSIS(), cw, types, matrix_samples=samples).round(2)
    """
    Validator.is_callable(method, "method")
    Validator.is_type_valid(central_weights, np.ndarray, "central_weights")
    Validator.is_type_valid(types, np.ndarray, "types")
    Validator.is_type_valid(k, (int, np.integer), "k")
    if (matrix is None) == (matrix_samples is None):
        raise ValueError("exactly one of matrix or matrix_samples should be given")

    wrapped = wrap_method(method, reverse_ranking=reverse_ranking)

    if matrix_samples is None:
        warnings.warn(
            "Confidence factors are being computed with deterministic criteria values, where "
            "every defined p_i^c equals 1 by construction. Pass matrix_samples to obtain an "
            "informative measure.",
            UserWarning,
            stacklevel=2,
        )
        samples = np.asarray(matrix, dtype=float)[None, ...]
    else:
        samples = np.asarray(matrix_samples, dtype=float)

    factors = np.full(central_weights.shape[0], np.nan)
    for i, weights in enumerate(central_weights):
        if np.isnan(weights).any():
            continue
        preferences = np.array([wrapped(sample, weights, types) for sample in samples])
        ranks = wrapped.rank(preferences)
        factors[i] = np.mean(ranks[:, i] <= k)
    return factors
