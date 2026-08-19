# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.smaa import weight_bounds


def test_weight_bounds_shape_and_ordering(simulation):
    low, high = weight_bounds(simulation)
    assert low.shape == high.shape == (6, 5)
    defined = ~np.isnan(low).any(axis=1)
    assert np.all(low[defined] <= high[defined])


def test_weight_bounds_widen_with_more_ranks(simulation):
    first_low, first_high = weight_bounds(simulation, k=1)
    third_low, third_high = weight_bounds(simulation, k=3)
    defined = ~np.isnan(first_low).any(axis=1)
    assert np.all(third_high[defined] >= first_high[defined] - 1e-12)
    assert np.all(third_low[defined] <= first_low[defined] + 1e-12)


def test_weight_bounds_quantiles_are_narrower_than_extremes(simulation):
    extreme_low, extreme_high = weight_bounds(simulation)
    quantile_low, quantile_high = weight_bounds(simulation, quantile=0.05)
    defined = ~np.isnan(extreme_low).any(axis=1)
    assert np.all(quantile_high[defined] <= extreme_high[defined] + 1e-12)
    assert np.all(quantile_low[defined] >= extreme_low[defined] - 1e-12)


def test_weight_bounds_undefined_when_never_preferred(types):
    from pymcdm.methods import TOPSIS

    from pysensmcda.smaa import simulate

    matrix = np.array([[9.0] * 5, [1.0] * 5, [2.0] * 5])
    low, high = weight_bounds(simulate(TOPSIS(), matrix, types, num_samples=300, seed=0))
    assert np.isnan(low[1]).all()
    assert np.isnan(high[1]).all()


def test_weight_bounds_requires_history(matrix, types):
    from pymcdm.methods import TOPSIS

    from pysensmcda.smaa import simulate

    result = simulate(TOPSIS(), matrix, types, num_samples=100, store="accumulate", seed=0)
    with raises(ValueError):
        weight_bounds(result)


def test_weight_bounds_invalid_quantile_error(simulation):
    with raises(ValueError):
        weight_bounds(simulation, quantile=0.7)
