# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..methods import MCDAMethod, wrap_method
from ..sampling import uniform_simplex
from ..utils import memory_guard
from ..validator import Validator
from .results import SimulationResult

__all__ = ["simulate"]


def _evaluate(method, matrices, weights, types, deterministic):
    """Evaluate the method over one chunk of samples, returning preferences."""
    if deterministic:
        return np.array([method(matrices, w, types) for w in weights])
    return np.array([method(m, w, types) for m, w in zip(matrices, weights, strict=True)])


@memory_guard
def simulate(
    method: MCDAMethod,
    matrix: np.ndarray,
    types: np.ndarray,
    weights: np.ndarray | None = None,
    num_samples: int = 10000,
    matrix_samples: np.ndarray | None = None,
    reverse_ranking: bool | None = None,
    store: str = "full",
    n_jobs: int = 1,
    seed: int | np.random.Generator | None = None,
) -> SimulationResult:
    """Run a Monte Carlo simulation for SMAA.

    Samples weights and optional decision matrices, evaluates an MCDA method, and
    records rankings. The returned `SimulationResult` can be used to calculate
    SMAA measures and rank-distribution metrics.

    Any method following `method(matrix, weights, types) -> preferences` is
    supported, which creates SMAA-TOPSIS and SMAA-VIKOR. For methods with internal
    normalization, central weights are descriptive rather than utility-theoretic.

    Parameters:
    ------------
    method: MCDAMethod
        MCDA method to evaluate.
    matrix: ndarray
        Decision matrix with shape `(m, n)`.
    types: ndarray
        Criterion types: `1` for profit and `-1` for cost.
    weights: ndarray or None, optional, default=None
        Sampled weight vectors. If `None`, samples uniformly from the weight
        simplex. A one-dimensional vector fixes weights across iterations.
    num_samples: int, optional, default=10000
        Number of iterations when not implied by sampled inputs.
    matrix_samples: ndarray or None, optional, default=None
        Sampled decision matrices with shape `(num_samples, m, n)`. If `None`,
        criteria values are treated as deterministic.
    reverse_ranking: bool or None, optional, default=None
        Explicit ranking direction; `None` reads it from the method.
    store: str, optional, default='full'
        Storage mode. `'full'` retains iteration-level results; `'accumulate'`
        retains only aggregates needed for rank acceptability and central weights.
    n_jobs: int, optional, default=1
        Number of workers used for method evaluation. Use `-1` for all cores.
    seed: int, Generator or None, optional, default=None
        Seed or generator for reproducibility of the default weight sampler.

    Returns:
    ---------
    SimulationResult
        Simulation results, including rank counts and first-rank weight sums.

    Example:
    ---------
    >>> from pymcdm.methods import TOPSIS
    >>> matrix = np.random.random((5, 3))
    >>> result = simulate(TOPSIS(), matrix, np.ones(3), num_samples=1000, seed=0)
    >>> result.rank_acceptability().sum(axis=1).round(6)
    array([1., 1., 1., 1., 1.])
    """
    Validator.is_callable(method, "method")
    Validator.is_type_valid(matrix, np.ndarray, "matrix")
    Validator.is_type_valid(types, np.ndarray, "types")
    Validator.is_in_list(types, [-1, 1], "types")
    Validator.is_type_valid(num_samples, (int, np.integer), "num_samples")
    Validator.is_positive_value(num_samples, var_name="num_samples")
    Validator.is_in_list(store, ["full", "accumulate"], "store")
    Validator.is_type_valid(n_jobs, (int, np.integer), "n_jobs")

    m, n = matrix.shape
    Validator.is_shape_equal(n, types.shape[0], "criteria in matrix", "types")

    wrapped = wrap_method(method, reverse_ranking=reverse_ranking)

    if weights is None:
        weight_samples = uniform_simplex(n, num_samples, seed)
    else:
        Validator.is_type_valid(weights, np.ndarray, "weights")
        weight_samples = np.atleast_2d(np.asarray(weights, dtype=float))
        Validator.is_shape_equal(weight_samples.shape[1], n, "weights columns", "criteria")
        if weight_samples.shape[0] == 1:
            weight_samples = np.repeat(weight_samples, num_samples, axis=0)
        num_samples = weight_samples.shape[0]

    deterministic_matrix = matrix_samples is None
    if deterministic_matrix:
        matrix_data = np.asarray(matrix, dtype=float)
    else:
        matrix_data = np.asarray(matrix_samples, dtype=float)
        if matrix_data.ndim != 3:
            raise ValueError(f"matrix_samples should be 3D of shape (num_samples, m, n), got {matrix_data.ndim}D")
        Validator.is_shape_equal(matrix_data.shape[0], num_samples, "matrix_samples", "weights")
        Validator.is_shape_equal(matrix_data.shape[1:], (m, n), "matrix_samples", "matrix")

    if n_jobs == 1:
        preferences = _evaluate(wrapped, matrix_data, weight_samples, types, deterministic_matrix)
    else:
        from joblib import Parallel, delayed

        chunks = np.array_split(np.arange(num_samples), max(abs(n_jobs) * 4, 1))
        pieces = Parallel(n_jobs=n_jobs)(
            delayed(_evaluate)(
                wrapped,
                matrix_data if deterministic_matrix else matrix_data[chunk],
                weight_samples[chunk],
                types,
                deterministic_matrix,
            )
            for chunk in chunks
            if len(chunk)
        )
        preferences = np.vstack(pieces)

    rankings = wrapped.rank(preferences)

    rank_counts = np.zeros((m, m))
    for i in range(m):
        rank_counts[i] = np.bincount(rankings[:, i] - 1, minlength=m)

    first_rank = rankings == 1
    first_rank_weight_sums = np.array([weight_samples[first_rank[:, i]].sum(axis=0) for i in range(m)])

    ordered_ranks = np.sort(rankings, axis=1)
    n_ties = int(np.sum((ordered_ranks[:, 1:] == ordered_ranks[:, :-1]).any(axis=1)))

    meta = {
        "method": wrapped.name,
        "deterministic_matrix": deterministic_matrix,
        "seed": seed,
        "store": store,
    }
    keep = store == "full"
    return SimulationResult(
        rank_counts=rank_counts,
        first_rank_weight_sums=first_rank_weight_sums,
        n_samples=num_samples,
        reverse_ranking=wrapped.reverse_ranking,
        weights=weight_samples if keep else None,
        preferences=preferences if keep else None,
        rankings=rankings if keep else None,
        n_ties=n_ties,
        meta=meta,
    )
