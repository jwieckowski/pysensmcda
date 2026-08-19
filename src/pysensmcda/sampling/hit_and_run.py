# Copyright (C) 2026 Bartosz Paradowski

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog

from ..validator import Validator

__all__ = ["hit_and_run"]


def hit_and_run(
    n: int,
    num_samples: int = 1000,
    constraints: tuple[np.ndarray, np.ndarray] | None = None,
    thin: int | None = None,
    burn_in: int | None = None,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Sample weight vectors uniformly from a constrained weight space.

    Implements the Hit-And-Run algorithm (Smith 1984) as applied to MCDA weight generation by
    Tervonen et al. (2013). It draws uniformly from `{w : w >= 0, sum(w) = 1, A w <= b}` for
    arbitrary linear constraints - the case where no analytic sampler exists, covering weight
    intervals, imprecise trade-off ratios, and mixtures of constraint types. For the two special
    cases that *do* have analytic samplers, prefer `uniform_simplex` and `ordered_simplex`:
    they are exact and far cheaper.

    Parameters:
    ------------
    n: int
        Number of criteria.
    num_samples: int, optional, default=1000
        Number of weight vectors to return (after thinning).
    constraints: tuple[ndarray, ndarray] or None, optional, default=None
        Optional `(A, b)` pair defining `A @ w <= b`. `None` means the unconstrained simplex.
    thin: int or None, optional, default=None
        Number of chain states between retained samples. Defaults to ``n``.
    burn_in: int or None, optional, default=None
        Number of initial states to discard. Defaults to `10 * n`.
    seed: int, Generator or None, optional, default=None
        Seed or generator for reproducibility.

    Returns:
    ---------
    ndarray
        Array of shape `(num_samples, n)` containing feasible weight vectors.

    Notes:
    -------
    The simplex is degenerate in `R^n` (it lies in the hyperplane `sum(w) = 1`), so the chain
    is run in an `(n - 1)`-dimensional parametrisation. The basis of that subspace must be
    **orthonormal**: a non-orthogonal parametrisation distorts the Lebesgue measure and the
    resulting samples are no longer uniform on the polytope. This transformation step is the
    subject of the correction published by van Valkenhoef et al. (2014) to the original
    algorithm, and is the single most common source of silently biased results.

    An interior starting point is found by maximising the constraint slack with a linear
    program; an empty feasible region is reported as an error rather than being sampled from.

    Example:
    ---------
    >>> from pysensmcda.sampling import weight_constraints
    >>> A, b = weight_constraints(3, bounds={0: (0.4, 0.6)})
    >>> weights = hit_and_run(3, num_samples=200, constraints=(A, b), seed=7)
    >>> bool(np.all(weights[:, 0] >= 0.4 - 1e-9) and np.all(weights[:, 0] <= 0.6 + 1e-9))
    True
    """
    Validator.is_type_valid(n, (int, np.integer), "n")
    Validator.is_positive_value(n, var_name="n")
    Validator.is_type_valid(num_samples, (int, np.integer), "num_samples")
    Validator.is_positive_value(num_samples, var_name="num_samples")

    if n == 1:
        return np.ones((num_samples, 1))

    thin = int(thin) if thin is not None else n
    burn_in = int(burn_in) if burn_in is not None else 10 * n
    Validator.is_positive_value(thin, var_name="thin")
    rng = np.random.default_rng(seed)

    if constraints is None:
        A_user, b_user = np.zeros((0, n)), np.zeros(0)
    else:
        A_user, b_user = constraints
        A_user = np.atleast_2d(np.asarray(A_user, dtype=float))
        b_user = np.atleast_1d(np.asarray(b_user, dtype=float))

    A_full = np.vstack([-np.eye(n), A_user]) if A_user.size else -np.eye(n)
    b_full = np.concatenate([np.zeros(n), b_user]) if b_user.size else np.zeros(n)

    origin = np.full(n, 1.0 / n)
    basis = null_space(np.ones((1, n)))  # (n, n-1), orthonormal columns
    A_y = A_full @ basis
    b_y = b_full - A_full @ origin

    start = _interior_point(A_y, b_y)

    dimension = basis.shape[1]
    total = burn_in + num_samples * thin
    kept = np.empty((num_samples, dimension))
    point = start
    index = 0
    for step in range(total):
        direction = rng.standard_normal(dimension)
        direction /= np.linalg.norm(direction)

        denominator = A_y @ direction
        slack = b_y - A_y @ point
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = slack / denominator
        upper = np.min(ratio[denominator > 1e-12], initial=np.inf)
        lower = np.max(ratio[denominator < -1e-12], initial=-np.inf)
        if not np.isfinite(upper) or not np.isfinite(lower) or upper <= lower:
            continue  # numerically degenerate direction; keep the current state

        point = point + direction * rng.uniform(lower, upper)
        if step >= burn_in and (step - burn_in) % thin == 0 and index < num_samples:
            kept[index] = point
            index += 1

    weights = origin + kept[:index] @ basis.T
    return np.clip(weights, 0.0, None)


def _interior_point(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Chebyshev-style interior point of `{y : A y <= b}`, maximising the constraint slack."""
    dimension = A.shape[1]
    if A.shape[0] == 0:
        return np.zeros(dimension)

    norms = np.linalg.norm(A, axis=1)
    objective = np.zeros(dimension + 1)
    objective[-1] = -1.0  # maximise the radius
    A_ub = np.hstack([A, norms.reshape(-1, 1)])
    result = linprog(
        objective,
        A_ub=A_ub,
        b_ub=b,
        bounds=[(None, None)] * dimension + [(0, None)],
        method="highs",
    )
    if not result.success or result.x[-1] <= 1e-12:
        raise ValueError(
            "The constrained weight space is empty or has zero volume; check the preference "
            "information passed to weight_constraints (intersecting several decision makers' "
            "constraints easily yields an empty set)."
        )
    return result.x[:dimension]
