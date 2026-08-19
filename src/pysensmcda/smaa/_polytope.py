# Copyright (C) 2026 Bartosz Paradowski

"""Geometry helpers for the exact SMAA linear-programming method.

Builds and analyzes favourable-weight polytopes for additive models with
deterministic criteria. Helpers construct constraints, find interior points,
enumerate vertices, and integrate over polytopes.

Calculations use an orthonormal `(n - 1)`-dimensional parametrization of
`sum(w) = 1`, preserving volume.
"""

from itertools import combinations
from math import factorial, sqrt

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, Delaunay

__all__ = [
    "favourable_system",
    "interior_point",
    "polytope_measure",
    "scale_utilities",
    "simplex_volume",
    "to_weight_space",
    "weight_space_basis",
]

TOLERANCE = 1e-9


def scale_utilities(matrix: np.ndarray, types: np.ndarray) -> np.ndarray:
    """Scale criterion values to partial utilities in `[0, 1]`.

    Uses the best and worst values for each criterion. Because it affects
    acceptability indices, it is part of the SMAA model configuration.
    """
    oriented = np.asarray(matrix, dtype=float) * np.asarray(types, dtype=float)
    worst, best = oriented.min(axis=0), oriented.max(axis=0)
    span = np.where(best - worst == 0, 1.0, best - worst)
    return (oriented - worst) / span


def weight_space_basis(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Origin and orthonormal basis of the hyperplane `sum(w) = 1`."""
    return np.full(n, 1.0 / n), null_space(np.ones((1, n)))


def to_weight_space(points: np.ndarray, origin: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Map points from the parametrised space back to weight vectors."""
    return origin + np.atleast_2d(points) @ basis.T


def simplex_volume(n: int) -> float:
    """Return the `(n - 1)`-dimensional volume of the normalized weight simplex."""
    return sqrt(n) / factorial(n - 1)


def favourable_system(
    utilities: np.ndarray,
    alternative: int | None,
    origin: np.ndarray,
    basis: np.ndarray,
    constraints: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Constraint system `A y <= b` of a favourable weight set, in the parametrised space.

    Combines non-negativity of the weights, any partial preference information, and - when
    `alternative` is given - the requirement that this alternative is at least as good as
    every other one. Passing `alternative=None` yields the feasible weight space itself,
    which is the denominator of the acceptability index.
    """
    n = utilities.shape[1]
    rows = [-np.eye(n)]
    rhs = [np.zeros(n)]

    if constraints is not None:
        user_A, user_b = constraints
        user_A = np.atleast_2d(np.asarray(user_A, dtype=float))
        if user_A.size:
            rows.append(user_A)
            rhs.append(np.atleast_1d(np.asarray(user_b, dtype=float)))

    if alternative is not None:
        others = np.delete(np.arange(utilities.shape[0]), alternative)
        rows.append(utilities[others] - utilities[alternative])  # u_k - u_i <= 0
        rhs.append(np.zeros(len(others)))

    A_w = np.vstack(rows)
    b_w = np.concatenate(rhs)
    return A_w @ basis, b_w - A_w @ origin


def interior_point(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Chebyshev centre of `{y : A y <= b}` and its inradius.

    Returns `(None, 0.0)` when the system is infeasible, and a zero radius when the polytope
    is non-empty but lower-dimensional - the case of an alternative that can only be the best
    one under weights satisfying an additional linear dependency, i.e. with zero acceptability.
    """
    dimension = A.shape[1]
    norms = np.linalg.norm(A, axis=1)
    objective = np.zeros(dimension + 1)
    objective[-1] = -1.0
    result = linprog(
        objective,
        A_ub=np.hstack([A, norms.reshape(-1, 1)]),
        b_ub=b,
        bounds=[(None, None)] * dimension + [(0, None)],
        method="highs",
    )
    if not result.success:
        return None, 0.0
    return result.x[:dimension], float(result.x[-1])


def _brute_force_vertices(A: np.ndarray, b: np.ndarray, max_combinations: int) -> np.ndarray:
    """Vertices of `{y : A y <= b}` by enumerating active constraint subsets."""
    n_rows, dimension = A.shape
    from math import comb

    if comb(n_rows, dimension) > max_combinations:
        raise ValueError(
            f"Exact vertex enumeration requires {comb(n_rows, dimension):,} candidate "
            f"systems, exceeding max_combinations={max_combinations:,}. "
            "This fallback is used for lower-dimensional polytopes or failed convex-hull "
            "computations. Use the Monte Carlo method instead."
        )

    vertices = []
    for rows in combinations(range(n_rows), dimension):
        sub_A, sub_b = A[list(rows)], b[list(rows)]
        if abs(np.linalg.det(sub_A)) < TOLERANCE:
            continue
        point = np.linalg.solve(sub_A, sub_b)
        if np.all(A @ point <= b + 1e-7):
            vertices.append(point)

    if not vertices:
        return np.zeros((0, dimension))
    unique = np.unique(np.round(np.array(vertices), 9), axis=0)
    return unique


def polytope_measure(
    A: np.ndarray,
    b: np.ndarray,
    max_combinations: int = 200_000,
) -> tuple[float, np.ndarray | None, int]:
    """Volume, centroid and affine dimension of `{y : A y <= b}`.

    Returns `(volume, centroid, dimension)`. A lower-dimensional polytope has zero volume but
    a well-defined centroid inside its own affine hull, which is exactly the situation of an
    alternative reported in the literature with a zero acceptability index and a printed
    central weight vector - and the situation Monte Carlo can never sample.
    """
    centre, radius = interior_point(A, b)
    if centre is None:
        return 0.0, None, -1  # empty: the alternative is dominated

    dimension = A.shape[1]
    if dimension == 1:  # two criteria: the polytope is an interval
        vertices = _brute_force_vertices(A, b, max_combinations)
        if len(vertices) == 0:
            return 0.0, None, -1
        low, high = vertices.min(), vertices.max()
        return float(high - low), np.array([(low + high) / 2]), int(high - low > TOLERANCE)

    if radius > 1e-7:
        from scipy.spatial import HalfspaceIntersection, QhullError

        try:
            halfspaces = np.hstack([A, -b.reshape(-1, 1)])
            vertices = HalfspaceIntersection(halfspaces, centre).intersections
        except (QhullError, ValueError):
            vertices = _brute_force_vertices(A, b, max_combinations)
    else:
        vertices = _brute_force_vertices(A, b, max_combinations)

    if len(vertices) == 0:
        return 0.0, None, -1
    if len(vertices) == 1:
        return 0.0, vertices[0], 0

    origin = vertices.mean(axis=0)
    centred = vertices - origin
    _, singular, right = np.linalg.svd(centred, full_matrices=False)
    rank = int(np.sum(singular > 1e-7))
    if rank == 0:
        return 0.0, origin, 0

    hull_basis = right[:rank]
    projected = centred @ hull_basis.T

    if rank == 1:
        low, high = projected.min(), projected.max()
        centroid = origin + ((low + high) / 2) * hull_basis[0]
        volume = float(high - low) if rank == dimension else 0.0
        return volume, centroid, rank

    triangulation = Delaunay(projected)
    total_volume = 0.0
    weighted = np.zeros(rank)
    for simplex in triangulation.simplices:
        points = projected[simplex]
        matrix = points[1:] - points[0]
        volume = abs(np.linalg.det(matrix)) / factorial(rank)
        total_volume += volume
        weighted += volume * points.mean(axis=0)

    centroid = origin + (weighted / total_volume) @ hull_basis if total_volume > 0 else origin
    measured = float(ConvexHull(projected).volume) if rank == dimension else 0.0
    return measured, centroid, rank
