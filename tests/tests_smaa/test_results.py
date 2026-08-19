# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.smaa import SimulationResult


def test_rank_acceptability_is_a_probability_matrix(simulation):
    indices = simulation.rank_acceptability()
    assert indices.shape == (6, 6)
    assert np.allclose(indices.sum(axis=1), 1)
    assert np.all(indices >= 0)


def test_rank_acceptability_columns_sum_to_one_without_ties(simulation):
    assert simulation.n_ties == 0
    assert np.allclose(simulation.rank_acceptability().sum(axis=0), 1)


def test_to_frame_rankings(simulation):
    frame = simulation.to_frame("rankings")
    assert frame.shape == (2000, 6)
    assert list(frame.columns) == [f"A{i + 1}" for i in range(6)]


def test_to_frame_rank_acceptability_works_without_history(matrix, types):
    from pymcdm.methods import TOPSIS

    from pysensmcda.smaa import simulate

    result = simulate(TOPSIS(), matrix, types, num_samples=100, store="accumulate", seed=0)
    frame = result.to_frame("rank_acceptability")
    assert frame.shape == (6, 6)


def test_to_frame_unknown_kind_error(simulation):
    with raises(ValueError):
        simulation.to_frame("something")


def test_require_history_reports_the_storage_mode(matrix, types):
    from pymcdm.methods import TOPSIS

    from pysensmcda.smaa import simulate

    result = simulate(TOPSIS(), matrix, types, num_samples=100, store="accumulate", seed=0)
    with raises(ValueError, match="store='accumulate'"):
        result.require_history("test")


def test_simulation_result_can_be_built_directly():
    result = SimulationResult(rank_counts=np.eye(2) * 10, first_rank_weight_sums=np.zeros((2, 3)), n_samples=10)
    assert result.n_alternatives == 2
    assert result.n_criteria == 3
    assert not result.stores_history


def test_to_frame_weights(simulation):
    frame = simulation.to_frame("weights")
    assert frame.shape == (2000, 5)
    assert list(frame.columns) == [f"w{j + 1}" for j in range(5)]


def test_to_frame_preferences(simulation):
    assert simulation.to_frame("preferences").shape == (2000, 6)


def test_to_frame_weights_requires_history(matrix, types):
    from pymcdm.methods import TOPSIS

    from pysensmcda.smaa import simulate

    result = simulate(TOPSIS(), matrix, types, num_samples=100, store="accumulate", seed=0)
    with raises(ValueError):
        result.to_frame("weights")
