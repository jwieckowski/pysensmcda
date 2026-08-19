# Copyright (c) 2026 Bartosz Paradowski

import numpy as np
from pytest import raises

from pysensmcda.smaa import holistic_acceptability, metaweights, rank_acceptability


def test_holistic_acceptability_is_bounded(simulation):
    values = holistic_acceptability(simulation)
    assert values.shape == (6,)
    assert np.all((values >= 0) & (values <= 1))


def test_holistic_acceptability_elitist_recovers_acceptability(simulation):
    values = holistic_acceptability(simulation, kind="elitist")
    assert np.allclose(values, rank_acceptability(simulation)[:, 0])


def test_holistic_acceptability_matches_manual_aggregation(simulation):
    values = holistic_acceptability(simulation, kind="inverse")
    expected = rank_acceptability(simulation) @ metaweights(6, "inverse")
    assert np.allclose(values, expected)


def test_holistic_acceptability_explicit_metaweights(simulation):
    alpha = np.linspace(1, 0, 6)
    assert np.allclose(holistic_acceptability(simulation, alpha=alpha), rank_acceptability(simulation) @ alpha)


def test_holistic_acceptability_surfaces_compromise_alternatives(simulation):
    # an alternative that is rarely first but often second scores better here than on acceptability
    indices = rank_acceptability(simulation)
    values = holistic_acceptability(simulation)
    compromise = np.argmax(indices[:, 1] - indices[:, 0])
    assert values[compromise] > indices[compromise, 0]


def test_holistic_acceptability_mismatched_alpha_error(simulation):
    with raises(ValueError):
        holistic_acceptability(simulation, alpha=np.ones(3))
