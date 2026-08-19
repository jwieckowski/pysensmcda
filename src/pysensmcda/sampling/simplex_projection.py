# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["project_to_simplex"]


def project_to_simplex(vectors: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the normalised weight simplex.

    Maps each input vector to its closest point satisfying `w >= 0` and `sum(w) = 1`.

    Parameters:
    ------------
    vectors: ndarray
        Vector with shape `(n,)` or array of vectors with shape `(n_vectors, n)`.

    Returns:
    ---------
    ndarray
        Projected vector or vectors with the same shape as `vectors`. Each output vector has
        non-negative entries and sums to `1`.

    Notes:
    -------
    Uses the sort-based projection algorithm described by Duchi et al. (2008).

    Example:
    ---------
    >>> project_to_simplex(np.array([0.5, 0.4, 0.4]))
    array([0.4, 0.3, 0.3])
    >>> project_to_simplex(np.array([1.2, -0.3, 0.1]))
    array([1., 0., 0.])
    """
    Validator.is_type_valid(vectors, np.ndarray, "vectors")

    values = np.atleast_2d(np.asarray(vectors, dtype=float))
    if values.ndim != 2:
        raise ValueError(f"vectors should be 1D or 2D, got {values.ndim}D")

    n = values.shape[1]
    sorted_values = np.sort(values, axis=1)[:, ::-1]
    cumulative = np.cumsum(sorted_values, axis=1)
    indices = np.arange(1, n + 1)

    condition = sorted_values - (cumulative - 1.0) / indices > 0
    rho = n - 1 - np.argmax(condition[:, ::-1], axis=1)
    theta = (cumulative[np.arange(len(values)), rho] - 1.0) / (rho + 1)

    projected = np.maximum(values - theta[:, None], 0.0)
    return projected[0] if np.ndim(vectors) == 1 else projected
