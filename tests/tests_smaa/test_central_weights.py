# Copyright (c) 2026 Bartosz Paradowski

import numpy as np

from pysensmcda.smaa import central_weights


def test_central_weights_shape_and_normalisation(simulation):
    weights = central_weights(simulation)
    assert weights.shape == (6, 5)
    supported = ~np.isnan(weights).any(axis=1)
    assert np.allclose(weights[supported].sum(axis=1), 1)
    assert np.all(weights[supported] >= 0)


def test_central_weights_are_undefined_when_never_preferred(types):
    from pymcdm.methods import TOPSIS

    from pysensmcda.smaa import simulate

    matrix = np.array([[9.0] * 5, [1.0] * 5, [2.0] * 5])
    result = simulate(TOPSIS(), matrix, types, num_samples=500, seed=0)
    weights = central_weights(result)
    assert not np.isnan(weights[0]).any()
    assert np.isnan(weights[1]).all()  # NaN rather than zero, which would read as "no criteria matter"


def test_central_weights_standard_error(simulation):
    weights, errors = central_weights(simulation, standard_error=True)
    assert errors.shape == weights.shape
    estimable = simulation.rank_counts[:, 0] > 1
    assert np.all(errors[estimable] >= 0)


def test_central_weights_error_undefined_for_a_single_favourable_sample(simulation):
    # the central weight vector of an alternative preferred exactly once is defined - it is that
    # one weight vector - but its standard error is not
    weights, errors = central_weights(simulation, standard_error=True)
    single = simulation.rank_counts[:, 0] == 1
    if single.any():
        assert not np.isnan(weights[single]).any()
        assert np.isnan(errors[single]).all()


def test_central_weights_error_shrinks_with_the_number_of_favourable_samples(matrix, types):
    from pymcdm.methods import TOPSIS

    from pysensmcda.smaa import simulate

    # the effective sample size is a_i * K, so more iterations mean tighter central weights.
    # Compared per alternative: raising K also lets rare winners appear, and those start out noisy.
    few = simulate(TOPSIS(), matrix, types, num_samples=1000, seed=0)
    many = simulate(TOPSIS(), matrix, types, num_samples=20000, seed=0)
    frequent = int(np.argmax(few.rank_counts[:, 0]))
    small = central_weights(few, standard_error=True)[1][frequent]
    large = central_weights(many, standard_error=True)[1][frequent]
    assert np.nanmax(large) < np.nanmax(small)


def test_central_weights_lie_inside_the_favourable_region(simulation):
    from pysensmcda.smaa import weight_bounds

    weights = central_weights(simulation)
    low, high = weight_bounds(simulation)
    supported = ~np.isnan(weights).any(axis=1)
    assert np.all(weights[supported] >= low[supported] - 1e-9)
    assert np.all(weights[supported] <= high[supported] + 1e-9)
