# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["spherical_simplex"]


def spherical_simplex(
    n: int,
    num_samples: int = 1000,
    normalise: bool = True,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Sample weights uniformly from the positive unit sphere.

    Optionally rescales samples to sum to one while preserving the spherical
    sampling distribution.

    Parameters:
    ------------
    n: int
        Number of criteria.
    num_samples: int, optional, default=1000
        Number of weight vectors to generate.
    normalise: bool, optional, default=True
        If `True`, rescale weights to sum to one. Otherwise, weights have unit
        Euclidean norm.
    seed: int, Generator or None, optional, default=None
        Seed or generator for reproducibility.

    Returns:
    ---------
    ndarray
        Weight vectors with shape `(num_samples, n)`.

    Example:
    ---------
    >>> weights = spherical_simplex(4, num_samples=10, normalise=False, seed=3)
    >>> np.allclose((weights ** 2).sum(axis=1), 1)
    True
    """
    Validator.is_type_valid(n, (int, np.integer), "n")
    Validator.is_positive_value(n, var_name="n")
    Validator.is_type_valid(num_samples, (int, np.integer), "num_samples")
    Validator.is_type_valid(normalise, bool, "normalise")

    rng = np.random.default_rng(seed)
    points = np.abs(rng.standard_normal((num_samples, n)))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    if normalise:
        points /= points.sum(axis=1, keepdims=True)
    return points
