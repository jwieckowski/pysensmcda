# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["rs_coefficient"]


def rs_coefficient(rankings: np.ndarray, n_alternatives: int | None = None) -> np.ndarray:
    """Ranking stability (RS) coefficient.

    The RS coefficient measures how consistently alternatives retain their ranking positions
    across multiple rankings. It is based on each alternative's observed position range relative
    to the maximum possible range: 1 indicates a fixed position, while 0 indicates occurrence
    at both the best and worst positions. The measure depends only on extreme positions, not
    their frequency.

    The measure reads any collection of rankings and is indifferent to how they were produced -
    weight perturbations, several MCDA methods, criteria removal, or a full SMAA simulation - so
    the same number is comparable across those settings.

    Parameters:
    ------------
    rankings: ndarray
        Array of shape `(n_rankings, m)` containing one ranking per row and one alternative per
        column. A one-dimensional array is interpreted as positions for a single alternative.
    n_alternatives: int or None, optional, default=None
        Total number of alternatives. If `None`, inferred from the number of columns. Specify this
        when `rankings` contains only a subset of alternatives.

    Returns:
    ---------
    ndarray
        Array of shape `(m,)` with coefficients in `[0, 1]`; higher means more stable.

    Example:
    ---------
    >>> rankings = np.array([[1, 2, 3], [1, 3, 2], [2, 1, 3]])
    >>> rs_coefficient(rankings).round(3)
    array([0.5, 0. , 0.5])
    """
    Validator.is_type_valid(rankings, np.ndarray, "rankings")

    values = np.asarray(rankings, dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError(f"rankings should be 1D or 2D, got {values.ndim}D")

    total = values.shape[1] if n_alternatives is None else int(n_alternatives)
    Validator.is_positive_value(total, var_name="n_alternatives")
    if total < 2:
        raise ValueError("at least two alternatives are needed for the coefficient to be defined")

    spans = values.max(axis=0) - values.min(axis=0)
    return (total - 1 - spans) / (total - 1)
