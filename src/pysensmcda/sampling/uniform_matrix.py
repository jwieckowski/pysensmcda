# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["uniform_matrix"]


def uniform_matrix(
    matrix: np.ndarray,
    absolute: float | np.ndarray | None = None,
    relative: float | np.ndarray | None = None,
    num_samples: int = 1000,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Sample decision matrices with uniform criterion uncertainty.

    Each value is sampled independently from an interval defined by absolute or
    relative tolerance.

    Parameters:
    ------------
    matrix: ndarray
        Nominal decision matrix with shape `(m, n)`.
    absolute: float, ndarray or None, optional, default=None
        Absolute tolerance; scalar, `(n,)` per-criterion or `(m, n)` per-cell. `NaN` marks
        criteria whose tolerance is given in `relative` instead.
    relative: float, ndarray or None, optional, default=None
        Relative tolerance as a fraction of `abs(x_ij)`; same broadcasting rules. `NaN` marks
        criteria covered by `absolute`.
    num_samples: int, optional, default=1000
        Number of matrices to generate.
    seed: int, Generator or None, optional, default=None
        Seed or generator for reproducibility.

    Returns:
    ---------
    ndarray
        Sampled decision matrices with shape `(num_samples, m, n)`.

    Example:
    ---------
    >>> matrix = np.array([[5.0, -1.5], [2.5, -3.8]])
    >>> samples = uniform_matrix(matrix, absolute=np.array([0.5, np.nan]),
    ...                          relative=np.array([np.nan, 0.1]), num_samples=100, seed=0)
    >>> samples.shape
    (100, 2, 2)
    """
    Validator.is_type_valid(matrix, np.ndarray, "matrix")
    Validator.is_type_valid(num_samples, (int, np.integer), "num_samples")
    Validator.is_positive_value(num_samples, var_name="num_samples")
    if absolute is None and relative is None:
        raise ValueError("at least one of absolute or relative tolerance should be given")

    values = np.asarray(matrix, dtype=float)
    delta = np.zeros_like(values)
    if absolute is not None:
        expanded = np.nan_to_num(np.broadcast_to(np.asarray(absolute, dtype=float), values.shape))
        delta = delta + expanded
    if relative is not None:
        expanded = np.nan_to_num(np.broadcast_to(np.asarray(relative, dtype=float), values.shape))
        delta = delta + expanded * np.abs(values)

    rng = np.random.default_rng(seed)
    offsets = rng.uniform(-1.0, 1.0, size=(num_samples, *values.shape))
    return values + offsets * delta
