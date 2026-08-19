# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..sampling import ordinal_values
from ..utils import memory_guard
from ..validator import Validator
from ._polytope import scale_utilities
from .smaa2 import SMAA2Results, smaa2

__all__ = ["smaa_o"]


def _additive(matrix: np.ndarray, weights: np.ndarray, types: np.ndarray) -> np.ndarray:
    return matrix @ weights


@memory_guard
def smaa_o(
    matrix: np.ndarray,
    types: np.ndarray,
    ordinal_criteria: list | np.ndarray,
    weights: np.ndarray | None = None,
    num_samples: int = 10000,
    matrix_samples: np.ndarray | None = None,
    metaweights_kind: str = "centroid",
    seed: int | np.random.Generator | None = None,
) -> SMAA2Results:
    """Run SMAA-O for mixed ordinal and cardinal criteria.

    SMAA-O handles numeric criteria alongside ordinal criteria. Ordinal values are
    sampled from utility assignments consistent with their stated ordering, without
    assuming distances between ranks.

    Parameters:
    ------------
    matrix: ndarray
        Decision matrix with shape `(m, n)`. Ordinal columns contain ranks where
        `1` is best; ties are allowed.
    types: ndarray
        Criterion types: `1` for profit and `-1` for cost. Values for ordinal
        criteria are ignored.
    ordinal_criteria: list or ndarray
        Indices of the columns to be treated as ordinal.
    weights: ndarray or None, optional, default=None
        Sampled weight vectors. If `None`, samples uniformly from the simplex.
    num_samples: int, optional, default=10000
        Number of Monte Carlo iterations.
    matrix_samples: ndarray or None, optional, default=None
        Sampled matrices representing uncertainty in cardinal criteria. Ordinal
        columns are replaced with sampled utility values.
    metaweights_kind: str, optional, default='centroid'
        Metaweight family used for the holistic acceptability index.
    seed: int, Generator or None, optional, default=None
        Seed or generator for reproducibility.

    Returns:
    ---------
    results: SMAA2Results
        The usual SMAA-2 measures, computed on the mixed model.

    Notes:
    -------
    SMAA-O uses additive utility aggregation. Ordinal criteria introduce
    criteria-space uncertainty, so confidence factors remain informative even when
    cardinal values are deterministic. Plugging an arbitrary MCDA method here would
    let its internal normalisation reinterpret the simulated ordinal values, which
    is why no `method` parameter is offered.

    Example:
    ---------
    >>> import numpy as np
    >>> from pysensmcda.smaa import smaa_o
    >>>
    >>> # third criterion is ordinal: alternative 2 best, then 1, then 3
    >>> matrix = np.array([
    ...     [250.0, 8.0, 2],
    ...     [310.0, 6.0, 1],
    ...     [180.0, 9.0, 3],
    ... ])
    >>> types = np.array([-1, 1, 1])
    >>> results = smaa_o(matrix, types, ordinal_criteria=[2], num_samples=10000, seed=0)
    >>> print(results.rank_acceptability.round(2))
    """
    Validator.is_type_valid(matrix, np.ndarray, "matrix")
    Validator.is_type_valid(types, np.ndarray, "types")
    Validator.is_type_valid(num_samples, (int, np.integer), "num_samples")

    m, n = matrix.shape
    ordinal = np.atleast_1d(np.asarray(ordinal_criteria, dtype=int))
    Validator.are_indexes_valid(ordinal, n, "ordinal_criteria")
    if len(ordinal) == 0:
        raise ValueError("ordinal_criteria is empty; use pysensmcda.smaa.smaa2 for purely cardinal problems")
    if len(ordinal) == n:
        raise ValueError("all criteria are ordinal; at least one cardinal criterion is needed for scaling")

    cardinal = np.setdiff1d(np.arange(n), ordinal)
    profit_types = np.ones(n)

    if matrix_samples is None:
        base = scale_utilities(matrix[:, cardinal], types[cardinal])
        utilities = np.repeat(base[None, ...], num_samples, axis=0)
    else:
        samples = np.asarray(matrix_samples, dtype=float)
        Validator.is_shape_equal(samples.shape[0], num_samples, "matrix_samples", "num_samples")
        utilities = np.array([scale_utilities(sample[:, cardinal], types[cardinal]) for sample in samples])

    full = np.empty((num_samples, m, n))
    full[:, :, cardinal] = utilities
    rng = np.random.default_rng(seed)
    for criterion in ordinal:
        full[:, :, criterion] = ordinal_values(matrix[:, criterion], num_samples, seed=rng)

    return smaa2(
        _additive,
        full.mean(axis=0),
        profit_types,
        weights=weights,
        num_samples=num_samples,
        matrix_samples=full,
        metaweights_kind=metaweights_kind,
        reverse_ranking=True,
        seed=seed,
    )
