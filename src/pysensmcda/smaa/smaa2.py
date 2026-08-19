# Copyright (C) 2026 Bartosz Paradowski

from dataclasses import dataclass, field

import numpy as np

from ..methods import MCDAMethod
from ..utils import memory_guard
from ..validator import Validator
from .central_weights import central_weights as compute_central_weights
from .confidence_factors import confidence_factors as compute_confidence_factors
from .cross_confidence_factors import cross_confidence_factors as compute_cross_confidence
from .holistic_acceptability import holistic_acceptability as compute_holistic
from .kbr_acceptability import kbr_acceptability as compute_kbr
from .rank_acceptability import rank_acceptability as compute_rank_acceptability
from .results import SimulationResult
from .simulate import simulate
from .weight_bounds import weight_bounds as compute_weight_bounds

__all__ = ["SMAA2Results", "smaa2"]


@dataclass
class SMAA2Results:
    """Class for keeping SMAA-2 results.

    Attributes:
    ------------
    rank_acceptability: ndarray
        Rank acceptability indices with shape `(m, m)`.
    rank_acceptability_error: ndarray
        Monte Carlo standard errors of rank acceptability indices.
    acceptability: ndarray
        First-rank acceptability indices with shape `(m,)`.
    central_weights: ndarray
        Central weight vectors with shape `(m, n)`, or `NaN` when undefined.
    central_weights_error: ndarray
        Monte Carlo standard errors of central weight vectors. Large values flag alternatives
        whose central weights rest on very few favourable iterations.
    weight_min: ndarray
        Lower bounds of favourable sampled weights, `NaN` where undefined.
    weight_max: ndarray
        Upper bounds of favourable sampled weights, `NaN` where undefined.
    confidence_factors: ndarray
        Cross-confidence factors with shape `(m, m)`, or `None` if not requested.
        Entry `[i, k]` is the probability that alternative `i` ranks first under
        the central weights of alternative `k`. The diagonal equals
        `confidence_factors`.
    holistic_acceptability: ndarray
        Holistic acceptability indices.
    kbr_acceptability: ndarray
        Cumulative rank acceptability indices.
    simulation: SimulationResult
        Underlying simulation, for computing further measures without re-running it.
    """

    rank_acceptability: np.ndarray
    rank_acceptability_error: np.ndarray
    acceptability: np.ndarray
    central_weights: np.ndarray
    central_weights_error: np.ndarray
    weight_min: np.ndarray
    weight_max: np.ndarray
    confidence_factors: np.ndarray
    cross_confidence_factors: np.ndarray | None
    holistic_acceptability: np.ndarray
    kbr_acceptability: np.ndarray
    simulation: SimulationResult = field(repr=False)


@memory_guard
def smaa2(
    method: MCDAMethod,
    matrix: np.ndarray,
    types: np.ndarray,
    weights: np.ndarray | None = None,
    num_samples: int = 10000,
    matrix_samples: np.ndarray | None = None,
    metaweights_kind: str = "centroid",
    cross_confidence: bool = False,
    reverse_ranking: bool | None = None,
    n_jobs: int = 1,
    seed: int | np.random.Generator | None = None,
) -> SMAA2Results:
    """Stochastic Multicriteria Acceptability Analysis (SMAA-2).
    ---------------------------------------------

    SMAA-2 samples the feasible weight space and estimates the probability that
    each alternative attains each rank. It is useful when criterion weights are
    unknown, uncertain, or contested.

    This function runs one simulation and derives the standard SMAA-2 measures.
    The underlying simulation is included in the result for calculating additional
    measures without rerunning it.

    Any MCDA method following the `pysensmcda` calling convention can be used, giving
    SMAA-TOPSIS, SMAA-VIKOR, SMAA-PROMETHEE and so on. For methods that are not additive value
    functions, the rank acceptability indices keep their probabilistic meaning, but the central
    weight vector becomes a descriptive centre of gravity rather than an estimate of a decision
    maker's utility weights.

    Parameters:
    ------------
    method: MCDAMethod
        MCDA method to evaluate.
    matrix: ndarray
        Decision matrix with alternatives in rows and criteria in columns.
    types: ndarray
        Criteria types: `1` for profit and `-1` for cost.
    weights: ndarray or None, optional, default=None
        Pre-sampled `(num_samples, n)` weight vectors expressing partial preference information,
        as produced by `pysensmcda.sampling`. `None` assumes a complete lack of preference
        information and samples the weight simplex uniformly.
    num_samples: int, optional, default=10000
        Number of Monte Carlo iterations.
    matrix_samples: ndarray or None, optional, default=None
        `(num_samples, m, n)` sampled decision matrices representing uncertain criteria values.
        `None` treats the criteria values as deterministic, in which case the confidence factors
        are uninformative by construction.
    metaweights_kind: str, optional, default='centroid'
        Metaweight family used for the holistic acceptability index.
    reverse_ranking: bool or None, optional, default=None
        Explicit ranking direction. If `None`, uses the method's default direction.
    n_jobs: int, optional, default=1
        Number of workers used for method evaluation.
    seed: int, Generator or None, optional, default=None
        Seed or generator for reproducibility.

    Returns:
    ---------
    results: SMAA2Results
        Object holding rank acceptabilities and their standard errors, acceptability indices,
        central weight vectors, confidence factors, holistic and kbr acceptabilities, and the
        underlying simulation.

    Example:
    ---------
    >>> import numpy as np
    >>> from pymcdm.methods import TOPSIS
    >>> from pysensmcda.sampling import uniform_matrix
    >>> from pysensmcda.smaa import smaa2
    >>>
    >>> matrix = np.array([
    ...     [5.0, -1.5, 15.0],
    ...     [2.5, -3.8, 25.0],
    ...     [3.0, -2.8, 10.0],
    ... ])
    >>> types = np.ones(3)
    >>>
    >>> # criteria values known only up to +/- 0.5, +/- 10% and +/- 10 respectively
    >>> samples = uniform_matrix(matrix, absolute=np.array([0.5, np.nan, 10.0]),
    ...                          relative=np.array([np.nan, 0.1, np.nan]),
    ...                          num_samples=10000, seed=0)
    >>>
    >>> results = smaa2(TOPSIS(), matrix, types, num_samples=10000,
    ...                 matrix_samples=samples, seed=0)
    >>> print(results.rank_acceptability.round(2))
    >>> print(results.central_weights.round(2))
    """
    Validator.is_callable(method, "method")
    Validator.is_type_valid(matrix, np.ndarray, "matrix")
    Validator.is_type_valid(types, np.ndarray, "types")

    simulation = simulate(
        method,
        matrix,
        types,
        weights=weights,
        num_samples=num_samples,
        matrix_samples=matrix_samples,
        reverse_ranking=reverse_ranking,
        store="full",
        n_jobs=n_jobs,
        seed=seed,
    )

    indices, errors = compute_rank_acceptability(simulation, standard_error=True)
    centres, centre_errors = compute_central_weights(simulation, standard_error=True)
    lower, upper = compute_weight_bounds(simulation)
    factors = compute_confidence_factors(
        method,
        centres,
        types,
        matrix=matrix if matrix_samples is None else None,
        matrix_samples=matrix_samples,
        reverse_ranking=reverse_ranking,
    )

    cross = None
    if cross_confidence:
        if matrix_samples is None:
            raise ValueError(
                "cross_confidence requires matrix_samples; with deterministic criteria values "
                "every defined confidence factor equals 1 by construction."
            )
        cross = compute_cross_confidence(method, centres, types, matrix_samples, reverse_ranking=reverse_ranking)

    return SMAA2Results(
        rank_acceptability=indices,
        rank_acceptability_error=errors,
        acceptability=indices[:, 0],
        central_weights=centres,
        central_weights_error=centre_errors,
        weight_min=lower,
        weight_max=upper,
        confidence_factors=factors,
        cross_confidence_factors=cross,
        holistic_acceptability=compute_holistic(simulation, kind=metaweights_kind),
        kbr_acceptability=compute_kbr(simulation),
        simulation=simulation,
    )
