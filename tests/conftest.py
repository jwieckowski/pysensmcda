# Copyright (c) 2026 Bartosz Paradowski

"""Shared fixtures for the sampling, smaa, eors and robustness test suites.

SMAA and EORS runs dominate the runtime of these tests, so the expensive objects are built once
per session and reused. Every fixture is seeded, so the values are identical on every run.
"""

import numpy as np
import pytest
from pymcdm.methods import TOPSIS

from pysensmcda.eors import eors, local_sensitivity
from pysensmcda.sampling import uniform_matrix
from pysensmcda.smaa import simulate, smaa2


@pytest.fixture(scope="session")
def matrix():
    """Small deterministic decision matrix, 6 alternatives and 5 profit criteria."""
    return np.random.default_rng(2026).random((6, 5))


@pytest.fixture(scope="session")
def types():
    return np.ones(5)


@pytest.fixture(scope="session")
def matrix_samples(matrix):
    return uniform_matrix(matrix, relative=0.1, num_samples=2000, seed=0)


@pytest.fixture(scope="session")
def simulation(matrix, types):
    return simulate(TOPSIS(), matrix, types, num_samples=2000, seed=0)


@pytest.fixture(scope="session")
def smaa2_results(matrix, types, matrix_samples):
    return smaa2(TOPSIS(), matrix, types, num_samples=2000, matrix_samples=matrix_samples, seed=0)


@pytest.fixture(scope="session")
def eors_results(matrix, types):
    return eors(TOPSIS(), matrix, types, step=0.1)


@pytest.fixture(scope="session")
def sensitivity(matrix, types, eors_results):
    return local_sensitivity(TOPSIS(), matrix, types, eors_results, num_samples=100, seed=0)


@pytest.fixture(scope="session")
def rankings():
    """Rankings with a stable winner, a mobile middle and a stable loser."""
    return np.array(
        [
            [1, 2, 3, 4],
            [1, 3, 2, 4],
            [1, 2, 3, 4],
            [1, 3, 2, 4],
        ]
    )
