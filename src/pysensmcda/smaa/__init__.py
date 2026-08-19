# Copyright (C) 2026 Bartosz Paradowski

"""Stochastic Multicriteria Acceptability Analysis (SMAA).

SMAA inverts the usual question of MCDA. Rather than asking which alternative wins for a given
weight vector, it asks which weight vectors would make each alternative win, and reports the
answer as probabilities. That makes it applicable exactly where weights are unavailable,
disputed, or expected to change over time.

Typical use runs the simulation once and derives every measure from it:

    >>> from pysensmcda.smaa import simulate, rank_acceptability, central_weights
    >>> result = simulate(TOPSIS(), matrix, types, num_samples=10000, seed=0)
    >>> b = rank_acceptability(result)
    >>> w = central_weights(result)

or, for the standard set of SMAA-2 measures at once, `smaa2`. Metrics that summarise the
resulting distribution of rankings rather than the weight space - decision entropy, pairwise
winning indices - live in `pysensmcda.robustness` and accept rankings.
Ordinal criteria are handled by `smaa_o`. For an additive value function with deterministic
criteria values there is also an exact route based on linear programming - `exact_acceptability`,
`exact_efficiency` and `exact_weight_bounds` - which carries no sampling error and reaches
regions of the weight space that have zero volume and that random sampling therefore never visits.

Because the rank function only ever compares preference values, the MCDA method is a free
parameter: any callable following the `pysensmcda` convention yields the corresponding
SMAA-<method> variant.

References:
------------
Lahdelma, R., Hokkanen, J., & Salminen, P. (1998). SMAA-stochastic multiobjective
acceptability analysis. European journal of operational research, 106(1), 137-143.

Lahdelma, R., Miettinen, K., & Salminen, P. (2003). Ordinal criteria in stochastic
multicriteria acceptability analysis (SMAA). European Journal of Operational
Research, 147(1), 117-127.

Lahdelma, R., & Salminen, P. (2001). SMAA-2: Stochastic multicriteria acceptability
analysis for group decision making. Operations research, 49(3), 444-454.

Tervonen, T., & Lahdelma, R. (2007). Implementing stochastic multicriteria acceptability
analysis. European journal of operational research, 178(2), 500-513.
"""

from .central_kbr_weights import central_kbr_weights
from .central_weights import central_weights
from .confidence_factors import confidence_factors
from .cross_confidence_factors import cross_confidence_factors
from .exact_acceptability import ExactAcceptabilityResults, exact_acceptability
from .exact_efficiency import exact_efficiency
from .exact_weight_bounds import exact_weight_bounds
from .holistic_acceptability import holistic_acceptability
from .kbr_acceptability import kbr_acceptability
from .metaweights import metaweights
from .rank_acceptability import rank_acceptability
from .results import SimulationResult
from .simulate import simulate
from .smaa2 import SMAA2Results, smaa2
from .smaa_o import smaa_o
from .weight_bounds import weight_bounds

__all__ = [
    "ExactAcceptabilityResults",
    "SMAA2Results",
    "SimulationResult",
    "central_kbr_weights",
    "central_weights",
    "confidence_factors",
    "cross_confidence_factors",
    "exact_acceptability",
    "exact_efficiency",
    "exact_weight_bounds",
    "holistic_acceptability",
    "kbr_acceptability",
    "metaweights",
    "rank_acceptability",
    "simulate",
    "smaa2",
    "smaa_o",
    "weight_bounds",
]
