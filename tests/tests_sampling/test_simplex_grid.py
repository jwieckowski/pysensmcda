# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.sampling import simplex_grid, simplex_grid_size


def test_simplex_grid_size_matches_combinatorial_formula():
    assert simplex_grid_size(3, 0.25) == 15
    assert simplex_grid_size(4, 0.01) == 176851
    assert simplex_grid_size(5, 0.05) == 10626


def test_simplex_grid_shape_and_normalisation():
    grid = simplex_grid(3, step=0.25)
    assert grid.shape == (15, 3)
    assert np.allclose(grid.sum(axis=1), 1)
    assert np.all(grid >= 0)


def test_simplex_grid_is_exhaustive_and_unique():
    grid = simplex_grid(4, step=0.2)
    assert len(np.unique(grid, axis=0)) == len(grid)
    assert len(grid) == simplex_grid_size(4, 0.2)


def test_simplex_grid_contains_vertices_and_barycentre():
    grid = simplex_grid(3, step=0.25)
    assert any(np.allclose(row, [1, 0, 0]) for row in grid)
    assert any(np.allclose(row, [0.25, 0.25, 0.5]) for row in grid)


def test_simplex_grid_guard_against_intractable_size():
    with raises(ValueError):
        simplex_grid(6, step=0.01, max_points=1000)


def test_simplex_grid_non_integer_step_error():
    with raises(ValueError):
        simplex_grid(3, step=0.3)


def test_simplex_grid_out_of_range_step_error():
    with raises(ValueError):
        simplex_grid(3, step=1.5)
