# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["ordinal_values"]


def ordinal_values(
    ranks: np.ndarray,
    num_samples: int = 1000,
    bounds: tuple[float, float] = (0.0, 1.0),
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Sample cardinal values consistent with ordinal ranks.

    Generates utility values for one ordinal criterion without assuming distances
    between rank levels. Equal ranks receive equal values.

    Parameters:
    ------------
    ranks: ndarray
        Ordinal ranks with shape `(m,)`, where `1` is best.
    num_samples: int, optional, default=1000
        Number of value assignments to generate.
    bounds: tuple[float, float], optional, default=(0.0, 1.0)
        Range of sampled values.
    seed: int, Generator or None, optional, default=None
        Seed or generator for reproducibility.

    Returns:
    ---------
    ndarray
        Sampled values with shape `(num_samples, m)`. Higher values are better and
        every sample respects the order specified by `ranks`.

    Example:
    ---------
    >>> values = ordinal_values(np.array([1, 3, 2, 1]), num_samples=100, seed=0)
    >>> bool(np.all(values[:, 0] == values[:, 3]) and np.all(values[:, 0] >= values[:, 2]))
    True
    """
    Validator.is_type_valid(ranks, np.ndarray, "ranks")
    Validator.is_type_valid(num_samples, (int, np.integer), "num_samples")
    Validator.is_positive_value(num_samples, var_name="num_samples")

    order = np.asarray(ranks)
    if order.ndim != 1:
        raise ValueError(f"ranks should be a 1D array of ordinal positions, got {order.ndim}D")
    low, high = float(bounds[0]), float(bounds[1])
    if high <= low:
        raise ValueError(f"bounds should satisfy low < high, got {bounds}")

    levels, inverse = np.unique(order, return_inverse=True)
    n_levels = len(levels)

    rng = np.random.default_rng(seed)
    if n_levels == 1:
        return np.full((num_samples, len(order)), (low + high) / 2)

    drawn = np.sort(rng.uniform(low, high, size=(num_samples, n_levels)), axis=1)[:, ::-1]
    return drawn[:, inverse]
