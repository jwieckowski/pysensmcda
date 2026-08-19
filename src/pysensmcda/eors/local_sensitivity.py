# Copyright (C) 2026 Bartosz Paradowski

from dataclasses import dataclass, field

import numpy as np

from ..methods import MCDAMethod, wrap_method
from ..sampling import local_neighborhood, project_to_simplex
from ..utils import memory_guard
from ..validator import Validator
from .degrees_of_confidence import degrees_of_confidence
from .eors import EORSResults
from .kde_modes import kde_modes

__all__ = ["LocalSensitivityResults", "local_sensitivity"]


@dataclass
class LocalSensitivityResults:
    """Class for keeping EORS local sensitivity results.

    Attributes:
    ------------
    preference_sensitivity: ndarray
        Representative preference sensitivities with shape `(m, n)`. Element
        `[i, j]` is the change in alternative `i` preference per unit increase in
        criterion `j` weight.
    confidence_sensitivity: ndarray
        Degree-of-confidence sensitivities with shape `(m, n)`.
    anchors: ndarray
        Reference weight vectors with shape `(m, n)` used for local analyses.
    baseline_preference: ndarray
        Representative preferences at the reference weight vectors, with shape `(m,)`.
    baseline_confidence: ndarray
        Degrees of confidence at the reference weight vectors, with shape `(m,)`.
    cri: ndarray
        Confidence range interval widths used for local analyses, with shape `(m,)`.
    delta: float
        Weight perturbation step.
    epsilon: float
        Radius of the sampled local neighbourhood.
    """

    preference_sensitivity: np.ndarray
    confidence_sensitivity: np.ndarray
    anchors: np.ndarray = field(repr=False)
    baseline_preference: np.ndarray = field(repr=False)
    baseline_confidence: np.ndarray = field(repr=False)
    delta: float = 0.02
    epsilon: float = 0.02
    cri: np.ndarray | None = None


@memory_guard
def local_sensitivity(
    method: MCDAMethod,
    matrix: np.ndarray,
    types: np.ndarray,
    results: EORSResults,
    delta: float = 0.02,
    epsilon: float = 0.02,
    num_samples: int = 200,
    cri: float | None = None,
    alpha: float = 0.5,
    doc: str = "aggregate",
    bw_method: str | float | None = "scott",
    mode_search: str = "grid",
    distribution: str = "ball",
    reverse_ranking: bool | None = None,
    seed: int | np.random.Generator | None = None,
) -> LocalSensitivityResults:
    """Calculate local sensitivity of EORS outcomes to weight perturbations.

    Estimates the change in representative preferences and degrees of confidence
    after increasing individual criterion weights near the weight-space regions
    supporting each alternative's EORS outcome.

    Parameters:
    ------------
    method: MCDAMethod
        MCDA method following the `method(matrix, weights, types) -> preferences` interface.
    matrix: ndarray
        Decision matrix with shape `(m, n)`, where rows represent alternatives and
        columns represent criteria.
    types: ndarray
        Criterion types with shape `(n,)`: `1` for profit and `-1` for cost.
    results: EORSResults
        Results returned by `pysensmcda.eors.eors`.
    delta: float, optional, default=0.02
        Weight perturbation step.
    epsilon: float, optional, default=0.02
        Radius of the local sampling neighbourhood.
    num_samples: int, optional, default=200
        Number of weight vectors sampled per neighbourhood.
    cri: float or None, optional, default=None
        Local confidence range interval width. If `None`, rescales the global EORS
        interval to the local preference range.
    alpha: float, optional, default=0.5
        Weight of the single degree of confidence in the aggregated result.
    doc: str, optional, default='aggregate'
        Which degree of confidence to differentiate: `'single'`, `'cross'` or `'aggregate'`.
    bw_method: str, float or None, optional, default='scott'
        Bandwidth selection method for kernel density estimation.
    mode_search: str, optional, default='grid'
        Method used to find KDE modes; see `pysensmcda.eors.kde_modes`.
    distribution: str, optional, default='ball'
        Neighbourhood shape, `'ball'` or `'normal'`.
    reverse_ranking: bool or None, optional, default=None
        Explicit ranking direction; `None` reads it from the method.
    seed: int, Generator or None, optional, default=None
        Random seed or generator.

    Returns:
    ---------
    results: LocalSensitivityResults
        Local sensitivity results containing preference and confidence sensitivity
        matrices, anchors, and baseline estimates.

    Notes:
    -------
    Sensitivities measure responses to feasible simplex-constrained weight changes,
    not independent partial derivatives. The baseline and perturbed neighbourhoods
    use common random samples to reduce sampling noise.

    Example:
    ---------
    >>> from pysensmcda.eors import eors, local_sensitivity, criterion_sensitivity_index
    >>> results = eors(TOPSIS(), matrix, types)
    >>> sensitivity = local_sensitivity(TOPSIS(), matrix, types, results, seed=0)
    >>> csi = criterion_sensitivity_index(sensitivity)
    """
    Validator.is_callable(method, "method")
    Validator.is_type_valid(matrix, np.ndarray, "matrix")
    Validator.is_type_valid(types, np.ndarray, "types")
    Validator.is_type_valid(results, EORSResults, "results")
    Validator.is_positive_value(delta, var_name="delta")
    Validator.is_positive_value(epsilon, var_name="epsilon")
    Validator.is_type_valid(num_samples, (int, np.integer), "num_samples")
    Validator.is_positive_value(num_samples, var_name="num_samples")
    Validator.is_in_range(alpha, 0, 1, "alpha")
    Validator.is_in_list(doc, ["single", "cross", "aggregate"], "doc")

    m, n = matrix.shape
    wrapped = wrap_method(method, reverse_ranking=reverse_ranking)
    if cri is not None:
        Validator.is_positive_value(cri, var_name="cri")

    # One seed per alternative, reused across the baseline and every perturbed direction, so the
    # neighbourhoods differ only by the shift of their centre.
    root = np.random.default_rng(seed)
    seeds = root.integers(0, 2**62, size=m)

    def sample(centre: np.ndarray, offset_seed: int) -> np.ndarray:
        neighbourhood = local_neighborhood(
            centre, epsilon=epsilon, num_samples=num_samples, distribution=distribution, seed=offset_seed
        )
        return np.array([wrapped(matrix, weight, types) for weight in neighbourhood])

    def evaluate(preferences: np.ndarray, band: float, index: int) -> tuple[float, float]:
        modes, _ = kde_modes(preferences, bw_method=bw_method, mode_search=mode_search)
        single, cross, aggregate = degrees_of_confidence(preferences, modes, cri=band, alpha=alpha)
        confidence = {"single": single, "cross": cross, "aggregate": aggregate}[doc]
        return modes[index], confidence[index]

    def rescale_cri(local_preferences: np.ndarray, index: int) -> float:
        """Keep the band as wide relative to the local spread as it was globally."""
        if cri is not None:
            return cri
        global_range = float(np.ptp(results.preferences[:, index]))
        local_range = float(np.ptp(local_preferences[:, index]))
        if global_range <= 0 or local_range <= 0:
            return results.cri
        return results.cri * local_range / global_range

    anchors = np.empty((m, n))
    preference_sensitivity = np.empty((m, n))
    confidence_sensitivity = np.empty((m, n))
    baseline_preference = np.empty(m)
    baseline_confidence = np.empty(m)
    bands = np.empty(m)

    for i in range(m):
        indices = results.cri_indices[i]
        if not len(indices):
            raise ValueError(
                f"Alternative {i} has no weight vectors inside its confidence range interval, so "
                "no anchor can be formed. Widen `cri` in the global eors() call."
            )
        anchor = results.weights[indices].mean(axis=0)
        anchors[i] = anchor

        baseline = sample(anchor, seeds[i])
        band = rescale_cri(baseline, i)
        bands[i] = band
        baseline_preference[i], baseline_confidence[i] = evaluate(baseline, band, i)

        for j in range(n):
            shifted = project_to_simplex(anchor + delta * np.eye(n)[j])
            preference, confidence = evaluate(sample(shifted, seeds[i]), band, i)
            preference_sensitivity[i, j] = (preference - baseline_preference[i]) / delta
            confidence_sensitivity[i, j] = (confidence - baseline_confidence[i]) / delta

    return LocalSensitivityResults(
        preference_sensitivity=preference_sensitivity,
        confidence_sensitivity=confidence_sensitivity,
        anchors=anchors,
        baseline_preference=baseline_preference,
        baseline_confidence=baseline_confidence,
        delta=delta,
        epsilon=epsilon,
        cri=bands,
    )
