# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pymcdm.methods import TOPSIS, VIKOR
from pytest import raises

from pysensmcda.methods import MCDAMethod, is_reverse_ranking, rank_preferences, wrap_method


def test_is_reverse_ranking_reads_pymcdm_methods():
    assert is_reverse_ranking(TOPSIS()) is True
    assert is_reverse_ranking(VIKOR()) is False


def test_is_reverse_ranking_defaults_for_plain_callables():
    assert is_reverse_ranking(lambda matrix, weights, types: matrix @ weights) is True
    assert is_reverse_ranking(lambda matrix, weights, types: matrix @ weights, default=False) is False


def test_is_reverse_ranking_reads_public_attribute():
    class Legacy:
        reverse_ranking = False

        def __call__(self, matrix, weights, types):
            return matrix @ weights

    assert is_reverse_ranking(Legacy()) is False


def test_is_reverse_ranking_not_callable_error():
    with raises(TypeError):
        is_reverse_ranking(42)


def test_rank_preferences_higher_is_better():
    assert np.array_equal(rank_preferences(np.array([0.7, 0.9, 0.2])), [2, 1, 3])


def test_rank_preferences_lower_is_better():
    assert np.array_equal(rank_preferences(np.array([0.7, 0.9, 0.2]), reverse_ranking=False), [2, 3, 1])


def test_rank_preferences_uses_competition_ranking_for_ties():
    # tied alternatives share the better position and the next one is left empty
    assert np.array_equal(rank_preferences(np.array([3.0, 3.0, 1.0])), [1, 1, 3])


def test_rank_preferences_two_dimensional():
    ranks = rank_preferences(np.array([[0.7, 0.9, 0.2], [0.1, 0.2, 0.3]]))
    assert ranks.shape == (2, 3)
    assert np.array_equal(ranks[1], [3, 2, 1])


def test_rank_preferences_three_dimensional_error():
    with raises(ValueError):
        rank_preferences(np.zeros((2, 2, 2)))


def test_wrap_method_resolves_ranking_direction():
    assert wrap_method(TOPSIS()).reverse_ranking is True
    assert wrap_method(VIKOR()).reverse_ranking is False


def test_wrap_method_explicit_direction_wins():
    assert wrap_method(TOPSIS(), reverse_ranking=False).reverse_ranking is False


def test_wrap_method_names_the_callable():
    assert wrap_method(TOPSIS()).name == "TOPSIS"
    assert wrap_method(lambda matrix, weights, types: matrix @ weights, name="wsm").name == "wsm"


def test_wrap_method_is_callable_and_returns_float_array():
    matrix = np.random.default_rng(0).random((4, 3))
    preferences = wrap_method(TOPSIS())(matrix, np.ones(3) / 3, np.ones(3))
    assert isinstance(preferences, np.ndarray)
    assert preferences.dtype == float
    assert preferences.shape == (4,)


def test_wrap_method_accepts_unnormalised_weights():
    # sensitivity analysis produces weights that do not sum to 1, which newer pymcdm rejects
    # unless validation is switched off; the wrapper has to do that on the caller's behalf
    matrix = np.random.default_rng(0).random((4, 3))
    preferences = wrap_method(TOPSIS())(matrix, np.array([0.5, 0.3, 0.1]), np.ones(3))
    assert np.all(np.isfinite(preferences))


def test_wrap_method_rank_uses_resolved_direction():
    wrapped = wrap_method(VIKOR())
    assert np.array_equal(wrapped.rank(np.array([0.7, 0.9, 0.2])), [2, 3, 1])


def test_wrap_method_is_idempotent():
    wrapped = wrap_method(TOPSIS())
    assert wrap_method(wrapped) is wrapped


def test_wrap_method_reports_failing_method_by_name():
    def broken(matrix, weights, types):
        raise RuntimeError("bad setup")

    with raises(ValueError, match="broken"):
        wrap_method(broken)(np.zeros((2, 2)), np.ones(2), np.ones(2))


def test_wrap_method_not_callable_error():
    with raises(TypeError):
        wrap_method("TOPSIS")


def test_protocol_is_satisfied_structurally():
    assert isinstance(TOPSIS(), MCDAMethod)
    assert isinstance(lambda matrix, weights, types: matrix @ weights, MCDAMethod)
