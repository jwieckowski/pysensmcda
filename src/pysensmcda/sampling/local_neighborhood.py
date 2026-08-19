# Copyright (C) 2026 Bartosz Paradowski

import numpy as np

from ..validator import Validator
from .simplex_projection import project_to_simplex

__all__ = ["local_neighborhood"]


def local_neighborhood(
    centre: np.ndarray,
    epsilon: float = 0.02,
    num_samples: int = 200,
    distribution: str = "ball",
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Sample weight vectors from a small neighbourhood of a reference weight vector.

    Where the samplers in the rest of this module explore the whole weight space, this one stays
    close to one configuration, which is what local sensitivity analysis needs: the question is
    not "what happens across all admissible preferences" but "what happens if these particular
    preferences shift a little".

    Parameters:
    ------------
    centre: ndarray
        Reference weight vector with shape `(n,)`.
    epsilon: float, optional, default=0.02
        Radius or standard deviation of the sampled perturbations.
    num_samples: int, optional, default=200
        Number of weight vectors to generate.
    distribution: str, optional, default='ball'
        Sampling distribution. `'ball'` samples uniformly from a Euclidean ball
        with radius `epsilon`. `'normal'` samples Gaussian offsets with standard
        deviation `epsilon`.
    seed: int, Generator or None, optional, default=None
        Random seed or generator.

    Returns:
    ---------
    ndarray
        Sampled weight vectors with shape `(num_samples, n)`. Each vector is
        projected onto the weight simplex.

    Notes:
    -------
    Projection may reduce the effective perturbation size near simplex boundaries.

    Example:
    ---------
    >>> centre = np.array([0.5, 0.3, 0.2])
    >>> a = local_neighborhood(centre, seed=0)
    >>> b = local_neighborhood(centre + np.array([0.02, 0, 0]), seed=0)
    >>> np.allclose(a.sum(axis=1), 1)
    True
    """
    Validator.is_type_valid(centre, np.ndarray, "centre")
    Validator.is_positive_value(epsilon, var_name="epsilon")
    Validator.is_type_valid(num_samples, (int, np.integer), "num_samples")
    Validator.is_positive_value(num_samples, var_name="num_samples")
    Validator.is_in_list(distribution, ["ball", "normal"], "distribution")

    n = len(centre)
    rng = np.random.default_rng(seed)

    if distribution == "normal":
        offsets = rng.normal(0.0, epsilon, size=(num_samples, n))
    else:
        directions = rng.standard_normal((num_samples, n))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        radii = epsilon * rng.random(num_samples) ** (1.0 / n)
        offsets = directions * radii[:, None]

    return project_to_simplex(np.asarray(centre, dtype=float) + offsets)
