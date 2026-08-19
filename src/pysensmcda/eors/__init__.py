# Copyright (C) 2026 Bartosz Paradowski

"""Exhaustive Objective Ranking Solution (EORS).

Provides exhaustive weight-space analysis for MCDA problems. EORS evaluates
alternatives over admissible weight vectors and derives representative
preference values, rankings, degrees of confidence, and local sensitivity
measures.

Global analysis:

    >>> from pysensmcda.eors import eors
    >>> results = eors(TOPSIS(), matrix, types, step=0.05)

Local analysis, which asks the complementary question of how the outcome responds when the weights
actually supporting it shift slightly:

    >>> from pysensmcda.eors import local_sensitivity, criterion_sensitivity_index, fragility_index
    >>> sensitivity = local_sensitivity(TOPSIS(), matrix, types, results, seed=0)
    >>> csi = criterion_sensitivity_index(sensitivity)
    >>> fi = fragility_index(csi)

References:
------------
Paradowski, B., & Salabun, W. (2024, December). Enhancing objective decision-making with
exhaustive objective ranking solution (EORS). In 2024 IEEE 63rd Conference on Decision
and Control (CDC) (pp. 8908-8913). IEEE.

Paradowski, B. (2025). Towards robust objective decision-making: sensitivity analysis
and comparative evaluation of the EORS approach. Procedia Computer Science, 270, 6223-6232.

Paradowski, B. (2025, October). Advancing Objective Decision-Making: An Enhanced EORS
Method for Robust Solutions. In European Conference on Artificial Intelligence (pp. 239-250).
Cham: Springer Nature Switzerland.

Paradowski, B. (2026, June). From Exhaustive Robustness to Local Sensitivity: An Extension
of the EORS Framework. In International Conference on Computational Science (pp. 434-447).
Cham: Springer Nature Switzerland.
"""

from .criterion_sensitivity_index import criterion_sensitivity_index
from .degrees_of_confidence import degrees_of_confidence
from .eors import EORSResults, eors
from .fragility_index import fragility_index
from .kde_modes import kde_modes
from .local_sensitivity import LocalSensitivityResults, local_sensitivity

__all__ = [
    "EORSResults",
    "LocalSensitivityResults",
    "criterion_sensitivity_index",
    "degrees_of_confidence",
    "eors",
    "fragility_index",
    "kde_modes",
    "local_sensitivity",
]
