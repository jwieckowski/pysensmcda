# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["uniform_simplex"]


def uniform_simplex(n: int, num_samples: int = 1000, seed: int | np.random.Generator | None = None) -> np.ndarray:
    """Draw weight vectors uniformly from the normalised weight simplex.

    Uses the sorted-uniforms construction (Rubinstein 1982): draw `n - 1` values from
    `U(0, 1)`, sort them, and take consecutive differences including the 0 and 1 endpoints.
    The result is uniform over `W = {w : w >= 0, sum(w) = 1}`, i.e. the total-lack-of-preference
    distribution assumed by SMAA.

    Parameters:
    ------------
    n: int
        Number of criteria.
    num_samples: int, optional, default=1000
        Number of weight vectors to generate.
    seed: int, Generator or None, optional, default=None
        Seed or generator for reproducibility.

    Returns:
    ---------
    ndarray
        `(num_samples, n)` array of weight vectors, each summing to 1.

    Notes:
    -------
    Drawing `n` independent uniforms and dividing by their sum does **not** give a uniform
    distribution on the simplex - it concentrates around the barycentre. Use this function
    (or `dirichlet_weights` with all-ones concentration, which is equivalent) instead.

    Example:
    ---------
    >>> weights = uniform_simplex(3, num_samples=5, seed=42)
    >>> np.allclose(weights.sum(axis=1), 1)
    True
    """
    Validator.is_type_valid(n, (int, np.integer), "n")
    Validator.is_positive_value(n, var_name="n")
    Validator.is_type_valid(num_samples, (int, np.integer), "num_samples")
    Validator.is_positive_value(num_samples, var_name="num_samples")

    rng = np.random.default_rng(seed)
    if n == 1:
        return np.ones((num_samples, 1))

    cuts = np.empty((num_samples, n + 1))
    cuts[:, 0] = 0.0
    cuts[:, -1] = 1.0
    cuts[:, 1:-1] = np.sort(rng.random((num_samples, n - 1)), axis=1)
    return np.diff(cuts, axis=1)
