# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator

__all__ = ["degrees_of_confidence"]


def degrees_of_confidence(
    preferences: np.ndarray,
    modes: np.ndarray,
    cri: float = 0.1,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate degrees of confidence for modal preference values.

    Computes the share of preference values within each alternative's confidence
    range interval and the share of all values in that interval belonging to the
    alternative.

    Parameters:
    ----------
    preferences: ndarray
        Preference values with shape `(n_weights, m)`, where rows represent weight
        vectors and columns represent alternatives.
    modes: ndarray
        Modal preference values with shape `(m,)`, typically returned by
        `pysensmcda.eors.kde_modes`.
    cri: float, optional, default=0.1
        Width of the confidence range interval centered on each mode.
    alpha: float, optional, default=0.5
        Weight of the single degree of confidence in the aggregated result.

    Returns:
    ---------
    tuple[ndarray, ndarray, ndarray]
        Single, cross, and aggregated degrees of confidence, each with shape `(m,)`.

    Notes:
    -------
    The confidence range interval for alternative `i` is
    `[modes[i] - cri / 2, modes[i] + cri / 2]`. Large `cri` values may cause the
    single degree of confidence to saturate at `1`.

    Example:
    ---------
    >>> modes, _ = kde_modes(preferences)
    >>> single, cross, aggregate = degrees_of_confidence(preferences, modes)
    """
    Validator.is_type_valid(preferences, np.ndarray, "preferences")
    Validator.is_type_valid(modes, np.ndarray, "modes")
    Validator.is_positive_value(cri, var_name="cri")
    Validator.is_in_range(alpha, 0, 1, "alpha")

    values = np.atleast_2d(np.asarray(preferences, dtype=float))
    Validator.is_shape_equal(values.shape[1], modes.shape[0], "preferences columns", "modes")

    n_weights, m = values.shape
    lower = modes - cri / 2
    upper = modes + cri / 2

    single = np.empty(m)
    cross = np.empty(m)
    for i in range(m):
        inside_band = (values >= lower[i]) & (values <= upper[i])  # every alternative, band of i
        own = inside_band[:, i].sum()
        single[i] = own / n_weights
        total = inside_band.sum()
        cross[i] = own / total if total else 0.0

    return single, cross, alpha * single + (1 - alpha) * cross
