# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["dirichlet_weights"]


def dirichlet_weights(
    n: int,
    num_samples: int = 1000,
    concentration: float | np.ndarray = 1.0,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Sample weight vectors from a Dirichlet distribution.

    A concentration of `1` gives uniform simplex samples. Higher values concentrate
    samples near equal weights, while lower values favor more extreme weights.

    Parameters:
    ------------
    n: int
        Number of criteria.
    num_samples: int, optional, default=1000
        Number of weight vectors to generate.
    concentration: float or ndarray, optional, default=1.0
        Dirichlet concentration; scalar (applied to all criteria) or `(n,)` array.
        All values must be positive.
    seed: int, Generator or None, optional, default=None
        Seed or generator for reproducibility.

    Returns:
    ---------
    ndarray
        Weight vectors with shape `(num_samples, n)` that sum to one.

    Example:
    ---------
    >>> tight = dirichlet_weights(3, num_samples=1000, concentration=50, seed=0)
    >>> bool(tight.std() < dirichlet_weights(3, num_samples=1000, seed=0).std())
    True
    """
    Validator.is_type_valid(n, (int, np.integer), "n")
    Validator.is_positive_value(n, var_name="n")
    Validator.is_type_valid(num_samples, (int, np.integer), "num_samples")
    Validator.is_positive_value(num_samples, var_name="num_samples")

    alpha = np.broadcast_to(np.asarray(concentration, dtype=float), (n,)).copy()
    if np.any(alpha <= 0):
        raise ValueError("concentration should be positive for every criterion")

    rng = np.random.default_rng(seed)
    return rng.dirichlet(alpha, size=num_samples)
