# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["fragility_index"]


def fragility_index(criterion_sensitivity: np.ndarray, normalise: bool = False) -> np.ndarray:
    """Calculate the fragility index (FI).

    Aggregates criterion sensitivity indices into one local weight-sensitivity
    score for each alternative.

    Parameters:
    ------------
    criterion_sensitivity: ndarray
        Criterion sensitivity index matrix with shape `(m, n)`, typically returned
        by `pysensmcda.eors.criterion_sensitivity_index`.
    normalise: bool, optional, default=False
        Divide by `sqrt(n)`, the largest attainable value when every entry is 1, giving a score in
        `[0, 1]` comparable across problems with different numbers of criteria.

    Returns:
    ---------
    ndarray
        Fragility scores with shape `(m,)`. Higher values indicate greater
        sensitivity to weight perturbations.

    Example:
    ---------
    >>> fi = fragility_index(csi)
    >>> int(fi.argmax())  # least robust alternative
    """
    Validator.is_type_valid(criterion_sensitivity, np.ndarray, "criterion_sensitivity")
    Validator.is_type_valid(normalise, bool, "normalise")

    values = np.atleast_2d(np.asarray(criterion_sensitivity, dtype=float))
    scores = np.sqrt(np.sum(values**2, axis=1))
    return scores / np.sqrt(values.shape[1]) if normalise else scores
