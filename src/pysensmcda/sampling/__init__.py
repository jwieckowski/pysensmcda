# Copyright (C) 2026 Bartosz Paradowski

"""Sampling utilities for weights and decision matrices.

Provides samplers for weight vectors, constrained weight spaces, local weight
perturbations, deterministic simplex grids, and uncertain decision matrices.
These functions return sampled arrays and do not evaluate MCDA methods.

Use `uniform_simplex` or `dirichlet_weights` for unconstrained weights,
`ordered_simplex` for ordered criteria importance, and `weight_constraints`
with `hit_and_run` for linear constraints. Use `uniform_matrix` for uncertain
criteria values and `ordinal_values` for ordinal input data.
"""

from .constraints import weight_constraints
from .dirichlet_weights import dirichlet_weights
from .hit_and_run import hit_and_run
from .local_neighborhood import local_neighborhood
from .ordered_simplex import ordered_simplex
from .ordinal_values import ordinal_values
from .simplex_grid import simplex_grid, simplex_grid_size
from .simplex_projection import project_to_simplex
from .spherical_simplex import spherical_simplex
from .uniform_matrix import uniform_matrix
from .uniform_simplex import uniform_simplex

__all__ = [
    "dirichlet_weights",
    "hit_and_run",
    "local_neighborhood",
    "ordered_simplex",
    "ordinal_values",
    "project_to_simplex",
    "simplex_grid",
    "simplex_grid_size",
    "spherical_simplex",
    "uniform_matrix",
    "uniform_simplex",
    "weight_constraints",
]
