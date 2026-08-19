# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.smaa import metaweights


def test_metaweights_are_normalised_by_the_first_rank():
    # the normalisation is alpha^1 = 1, not sum(alpha) = 1
    for kind in ("centroid", "linear", "inverse", "elitist"):
        assert np.isclose(metaweights(6, kind)[0], 1.0)


def test_metaweights_are_non_increasing():
    for kind in ("centroid", "linear", "inverse", "elitist"):
        assert np.all(np.diff(metaweights(8, kind)) <= 1e-12)


def test_metaweights_are_non_negative():
    for kind in ("centroid", "linear", "inverse", "elitist"):
        assert np.all(metaweights(8, kind) >= 0)


def test_metaweights_centroid_formula():
    ranks = np.arange(1, 6)
    tail = np.array([sum(1 / i for i in range(r, 6)) for r in ranks])
    assert np.allclose(metaweights(5), tail / tail[0])


def test_metaweights_linear_formula():
    assert np.allclose(metaweights(5, "linear"), [(5 - r) / 4 for r in range(1, 6)])


def test_metaweights_inverse_formula():
    assert np.allclose(metaweights(5, "inverse"), [1 / r for r in range(1, 6)])


def test_metaweights_elitist_recovers_the_acceptability_index():
    assert np.array_equal(metaweights(4, "elitist"), [1, 0, 0, 0])


def test_metaweights_centroid_concentrates_more_mass_on_the_best_ranks():
    # values are normalised by alpha^1 = 1, so families are compared by their share of total mass
    def share(kind, best=3):
        alpha = metaweights(8, kind)
        return alpha[:best].sum() / alpha.sum()

    assert share("centroid") > share("linear")
    assert share("elitist") > share("centroid")


def test_metaweights_inverse_is_flatter_over_the_worst_ranks_than_centroid():
    # inverse weights spread mass more evenly at the bottom, so they barely tell those ranks apart
    assert np.diff(metaweights(8, "inverse"))[-3:].max() > np.diff(metaweights(8))[-3:].max()


def test_metaweights_single_rank():
    assert np.array_equal(metaweights(1, "linear"), [1.0])


def test_metaweights_unknown_kind_error():
    with raises(ValueError):
        metaweights(5, "roc")
