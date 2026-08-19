# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator
from .local_sensitivity import LocalSensitivityResults

__all__ = ["criterion_sensitivity_index"]


def criterion_sensitivity_index(results: LocalSensitivityResults, alpha: float = 0.5) -> np.ndarray:
    """Calculate the criterion sensitivity index (CSI).

    Combines preference and degree-of-confidence sensitivities into a normalized
    criterion-level measure of local influence for each alternative.

    Parameters:
    ------------
    results: LocalSensitivityResults
        Results returned by `pysensmcda.eors.local_sensitivity`.
    alpha: float, optional, default=0.5
        Weight assigned to preference sensitivity. Confidence sensitivity receives `1 - alpha`.

    Returns:
    ---------
    ndarray
        Criterion sensitivity indices with shape `(m, n)` and values in `[0, 1]`.

    Notes:
    -------
    The index combines normalized absolute preference and confidence sensitivities.
    It indicates influence magnitude only; use the underlying sensitivity matrices
    to determine the direction of change. Values are normalized within one
    decision problem and are not directly comparable across problems.

    Example:
    ---------
    >>> csi = criterion_sensitivity_index(sensitivity)
    >>> csi.argmax(axis=1)  # most influential criterion per alternative
    """
    Validator.is_type_valid(results, LocalSensitivityResults, "results")
    Validator.is_in_range(alpha, 0, 1, "alpha")

    def normalise(matrix: np.ndarray) -> np.ndarray:
        largest = np.abs(matrix).max()
        return np.abs(matrix) / largest if largest > 0 else np.zeros_like(matrix)

    return alpha * normalise(results.preference_sensitivity) + (1 - alpha) * normalise(results.confidence_sensitivity)
