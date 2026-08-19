# Copyright (C) 2026 Bartosz Paradowski

"""Robustness metrics for collections of rankings.

Provides method-independent metrics for evaluating the stability and
distribution of alternative positions across multiple rankings. Functions
accept rankings from SMAA simulations, weight grids, or sensitivity analyses.

The module includes range-based stability and balance-point coefficients, as
well as entropy-based measures for rank distributions.
"""

from .bp_coefficient import bp_coefficient
from .entropy_choice import entropy_choice
from .entropy_ranking import entropy_ranking
from .pairwise_winning_indices import pairwise_winning_indices
from .rs_coefficient import rs_coefficient

__all__ = [
    "bp_coefficient",
    "entropy_choice",
    "entropy_ranking",
    "pairwise_winning_indices",
    "rs_coefficient",
]
