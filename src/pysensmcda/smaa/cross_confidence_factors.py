# Copyright (C) 2026 Bartosz Paradowski
import numpy as np

from ..methods import MCDAMethod, wrap_method
from ..validator import Validator

__all__ = ["cross_confidence_factors"]


def cross_confidence_factors(
    method: MCDAMethod,
    central_weights: np.ndarray,
    types: np.ndarray,
    matrix_samples: np.ndarray,
    reverse_ranking: bool | None = None,
) -> np.ndarray:
    """Compute SMAA cross-confidence factors.

    Entry `[i, k]` is the probability that alternative `i` ranks first when using
    the central weights of alternative `k`. The diagonal contains ordinary
    confidence factors.

    Parameters:
    ------------
    method: MCDAMethod
        MCDA method to evaluate.
    central_weights: ndarray
        entral weight vectors with shape `(m, n)`. `NaN` rows yield `NaN` columns.
    types: ndarray
        Criterion types: `1` for profit and `-1` for cost.
    matrix_samples: ndarray
        Sampled decision matrices with shape `(K, m, n)`.
    reverse_ranking: bool or None, optional, default=None
        Explicit ranking direction; `None` reads it from the method.

    Returns:
    ---------
    ndarray
        Cross-confidence matrix with shape `(m, m)`.

    Example:
    ---------
    >>> cross = cross_confidence_factors(TOPSIS(), cw, types, samples)
    >>> np.allclose(np.diag(cross), confidence_factors(TOPSIS(), cw, types, matrix_samples=samples))
    True
    """
    Validator.is_callable(method, "method")
    Validator.is_type_valid(central_weights, np.ndarray, "central_weights")
    Validator.is_type_valid(types, np.ndarray, "types")
    Validator.is_type_valid(matrix_samples, np.ndarray, "matrix_samples")

    wrapped = wrap_method(method, reverse_ranking=reverse_ranking)
    samples = np.asarray(matrix_samples, dtype=float)
    m = central_weights.shape[0]

    factors = np.full((m, m), np.nan)
    for k, weights in enumerate(central_weights):
        if np.isnan(weights).any():
            continue
        preferences = np.array([wrapped(sample, weights, types) for sample in samples])
        ranks = wrapped.rank(preferences)
        factors[:, k] = (ranks == 1).mean(axis=0)
    return factors
