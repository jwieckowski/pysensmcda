# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["bp_coefficient"]


def bp_coefficient(rankings: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Balance point (BP) coefficient.

    Places an alternative's reference position within the range of positions it takes across a
    collection of rankings, relative to its median. The reference is usually the position from an
    unperturbed, baseline analysis, and the question is whether that position is representative of
    how the alternative behaves or sits at the edge of what it can achieve.

    The sign says which way the reference leans against the median - negative towards better
    positions, positive towards worse - and the magnitude says how far towards the extreme it goes,
    reaching 1 at the boundary. A reference near zero means the baseline result is typical; a
    reference near 1 in magnitude means the baseline caught the alternative at its best or worst,
    and should not be relied on alone.

    This complements `rs_coefficient`: stability describes the width of the range, balance point
    describes where inside it the result of interest falls. A narrow range with the reference at
    its edge and a wide range with the reference at its centre are different situations.

    Parameters:
    ------------
    rankings: ndarray
        Rankings with shape `(n_rankings, m)`, where rows represent rankings and columns represent
        alternatives.
    reference: ndarray
        Reference positions with shape `(m,)`.

    Returns:
    ---------
    ndarray
        BP coefficients with shape `(m,)` in `[-1, 1]`. Returns `NaN` when an
        alternative has a constant position equal to its reference position.
        Reference positions outside the observed range are clipped to `-1` or `1`.

    Example:
    ---------
    >>> rankings = np.array([[1, 2, 3], [2, 1, 3], [3, 2, 1]])
    >>> bp_coefficient(rankings, np.array([1, 2, 3])).round(3)
    array([-1.,  0.,  0.])
    """
    Validator.is_type_valid(rankings, np.ndarray, "rankings")
    Validator.is_type_valid(reference, np.ndarray, "reference")

    values = np.atleast_2d(np.asarray(rankings, dtype=float))
    anchors = np.asarray(reference, dtype=float).ravel()
    Validator.is_shape_equal(values.shape[1], anchors.shape[0], "rankings columns", "reference")

    lowest = values.min(axis=0)
    highest = values.max(axis=0)
    middle = np.median(values, axis=0)

    coefficients = np.full(values.shape[1], np.nan)
    for i in range(values.shape[1]):
        if highest[i] - lowest[i] == 0 and anchors[i] == middle[i]:
            continue  # the alternative never moves and the reference agrees: undefined
        offset = anchors[i] - middle[i]
        if offset == 0:
            coefficients[i] = 0.0
            continue
        extreme = highest[i] if offset > 0 else lowest[i]
        if extreme == middle[i]:
            coefficients[i] = np.sign(offset)  # reference lies outside the observed range
        else:
            # a reference position outside the observed range is clipped to -1 or 1
            coefficients[i] = np.clip(np.sign(offset) * offset / (extreme - middle[i]), -1.0, 1.0)
    return coefficients
