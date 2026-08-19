# Copyright (C) 2026 Bartosz Paradowski

from math import comb

import numpy as np

from ..validator import Validator

__all__ = ["simplex_grid", "simplex_grid_size"]


def simplex_grid_size(n: int, step: float) -> int:
    """Number of points in the simplex lattice for `n` criteria and the given step.

    The lattice with step `1/N` contains `C(N + n - 1, n - 1)` points, which grows very
    quickly: 5 criteria with step 0.01 already give 4 598 126 weight vectors, 6 criteria
    give 96 560 646. Call this before `simplex_grid` to size the computation.

    Parameters:
    ------------
    n: int
        Number of criteria.
    step: float
        Grid resolution; `1 / step` must be (close to) an integer.

    Returns:
    ---------
    int
        Number of grid points.

    Example:
    ---------
    >>> simplex_grid_size(4, 0.01)
    176851
    """
    Validator.is_type_valid(n, (int, np.integer), "n")
    Validator.is_positive_value(n, var_name="n")
    divisions = _divisions(step)
    return comb(divisions + n - 1, n - 1)


def _divisions(step: float) -> int:
    Validator.is_type_valid(step, (float, int, np.floating, np.integer), "step")
    if not 0 < step <= 1:
        raise ValueError(f"step should lie in (0, 1], got {step}")
    divisions = round(1 / step)
    if abs(divisions * step - 1.0) > 1e-9:
        raise ValueError(f"1 / step should be an integer, got 1 / {step} = {1 / step}")
    return divisions


def simplex_grid(n: int, step: float = 0.1, max_points: int | None = 5_000_000) -> np.ndarray:
    """Generate an exhaustive weight grid on the normalized simplex.

    Returns all weight vectors with components that are multiples of `step` and
    sum to one.

    Parameters:
    ------------
    n: int
        Number of criteria.
    step: float, optional, default=0.1
        Grid resolution; `1 / step` must be an integer.
    max_points: int or None, optional, default=5000000
        Guard against accidentally requesting an intractable grid. `None` disables the check.

    Returns:
    ---------
    ndarray
        Weight vectors with shape `(simplex_grid_size(n, step), n)`.

    Example:
    ---------
    >>> grid = simplex_grid(3, step=0.25)
    >>> grid.shape
    (15, 3)
    >>> np.allclose(grid.sum(axis=1), 1)
    True
    """
    Validator.is_type_valid(n, (int, np.integer), "n")
    Validator.is_positive_value(n, var_name="n")
    divisions = _divisions(step)

    size = comb(divisions + n - 1, n - 1)
    if max_points is not None and size > max_points:
        raise ValueError(
            f"simplex_grid({n}, step={step}) would produce {size:,} weight vectors, above the "
            f"max_points={max_points:,} guard. Use a coarser step, fewer criteria, or raise "
            "max_points explicitly if the computation is intended."
        )

    if max_points is not None:
        Validator.is_type_valid(max_points, (int, np.integer), "max_points")
        Validator.is_positive_value(max_points, var_name="max_points")

    points = np.empty((size, n), dtype=np.int64)
    row = 0
    counts = np.zeros(n, dtype=np.int64)

    def _fill(index: int, remaining: int) -> None:
        nonlocal row
        if index == n - 1:
            counts[index] = remaining
            points[row] = counts
            row += 1
            return
        for value in range(remaining + 1):
            counts[index] = value
            _fill(index + 1, remaining - value)

    _fill(0, divisions)
    return points / divisions
