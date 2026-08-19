# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator
from .metaweights import metaweights as build_metaweights
from .results import SimulationResult

__all__ = ["holistic_acceptability"]


def holistic_acceptability(
    result: SimulationResult,
    kind: str = "centroid",
    alpha: np.ndarray | None = None,
) -> np.ndarray:
    """Compute SMAA-2 holistic acceptability indices.

    Combines rank acceptability indices into one score per alternative using
    higher weights for better ranks. This can highlight alternatives that perform
    consistently well without ranking first most often.

    Parameters:
    ------------
    result: SimulationResult
        Outcome of `pysensmcda.smaa.simulate`.
    kind: str, optional, default='centroid'
        Metaweight family used to weight ranks. Ignored when `alpha` is provided.
    alpha: ndarray or None, optional, default=None
        Explicit `(m,)` metaweights, overriding `kind`. Should be non-negative and
        non-increasing; a warning-free run does not check that.

    Returns:
    ---------
    ndarray
        Holistic acceptability indices with shape `(m,)`.

    Example:
    ---------
    >>> holistic_acceptability(result).round(3)
    >>> holistic_acceptability(result, kind='inverse').round(3)
    """
    Validator.is_type_valid(result, SimulationResult, "result")

    indices = result.rank_acceptability()
    if alpha is None:
        weights = build_metaweights(indices.shape[1], kind)
    else:
        Validator.is_type_valid(alpha, np.ndarray, "alpha")
        Validator.is_shape_equal(alpha.shape[0], indices.shape[1], "alpha", "ranks")
        weights = np.asarray(alpha, dtype=float)

    return indices @ weights
