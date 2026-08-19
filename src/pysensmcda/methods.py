"""Interfaces for pluggable MCDA methods.

Functions accepting a `method` or `methods` argument support any callable with
the following signature::

    method(matrix, weights, types, **kwargs) -> preferences

This includes `pymcdm` method instances and compatible custom functions,
lambdas, or callable objects. No inheritance or registration is required.

For methods that need extra, one-time setup (e.g. `COMET`, which needs
alternatives' bounds and a `MethodExpert`), wrap them in a plain function
matching the same 3-argument convention:

    >>> from pymcdm.methods import COMET, TOPSIS
    >>> from pymcdm.methods.comet_tools import MethodExpert
    >>> import numpy as np
    >>>
    >>> def comet_method(matrix, weights, types):
    ...     bounds = np.vstack((matrix.min(axis=0), matrix.max(axis=0))).T
    ...     expert = MethodExpert(TOPSIS(), weights, types)
    ...     return COMET(bounds, expert)(matrix)

`MCDAMethod` is a typing protocol for static analysis only; methods are
accepted through structural typing at runtime.

Ranking direction
-----------------
Methods may expose `reverse_ranking` or `_reverse_ranking` to indicate whether
higher preference values are better. An explicit `reverse_ranking` argument
overrides this value. If no direction is advertised, higher values are assumed
to be better.

"""

import inspect
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.stats import rankdata

from .validator import Validator

__all__ = ["MCDAMethod", "is_reverse_ranking", "rank_preferences", "wrap_method"]


@runtime_checkable
class MCDAMethod(Protocol):
    """Structural type for a callable accepted wherever `pysensmcda` expects an MCDA method.

    Satisfied by any `pymcdm.methods.mcda_method.MCDA_method` or any user-defined callable
    following the same convention. A method must be callable as `(matrix, weights, types) -> preferences`.
    Methods may accept additional keyword arguments, including `validation`.

    Optionally, a method may define `reverse_ranking` or `_reverse_ranking` to
    indicate whether higher preference values are better. If absent, `True` is
    assumed.
    """

    def __call__(self, matrix: np.ndarray, weights: np.ndarray, types: np.ndarray, **kwargs) -> np.ndarray: ...


def is_reverse_ranking(method: MCDAMethod, default: bool = True) -> bool:
    """Return the ranking direction of an MCDA method.

    Checks `_reverse_ranking` and `reverse_ranking` attributes. If neither is
    available, returns `default`.

    Parameters:
    ------------
    method: MCDAMethod
        MCDA method callable.
    default: bool, optional, default=True
        Fallback ranking direction. `True` means higher preference values are better.

    Returns:
    ---------
    bool
        Whether higher preference values indicate better alternatives.

    Notes:
    -------
    `pymcdm` renamed this attribute from the public `reverse_ranking` (<= 1.2) to the private
    `_reverse_ranking` (>= 1.3); both spellings are checked, private first.

    Example:
    ---------
    >>> from pymcdm.methods import TOPSIS, VIKOR
    >>> is_reverse_ranking(TOPSIS())
    True
    >>> is_reverse_ranking(VIKOR())
    False
    >>> is_reverse_ranking(lambda matrix, weights, types: matrix @ weights)
    True
    """
    Validator.is_callable(method, "method")
    Validator.is_type_valid(default, bool, "default")

    for attr in ("_reverse_ranking", "reverse_ranking"):
        value = getattr(method, attr, None)
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
    return default


def rank_preferences(preferences: np.ndarray, reverse_ranking: bool = True) -> np.ndarray:
    """Turn preference values into integer ranks, 1 being the best position.

    Ties share the best available position and the following positions are left empty
    (competition ranking: 1, 1, 3), matching the convention of the original SMAA
    implementations. Fractional (averaged) ranks are deliberately *not* used, as they
    cannot index rank-count matrices and would break the probabilistic interpretation
    of rank acceptability indices.

    Parameters:
    ------------
    preferences: ndarray
        Preference values with shape `(m,)` or `(n_samples, m)`.
    reverse_ranking: bool, optional, default=True
        If `True`, higher preference values receive better ranks.

    Returns:
    ---------
    ndarray
        Integer ranks of the same shape as `preferences`.

    Example:
    ---------
    >>> rank_preferences(np.array([0.7, 0.9, 0.2]))
    array([2, 1, 3])
    >>> rank_preferences(np.array([0.7, 0.9, 0.2]), reverse_ranking=False)
    array([2, 3, 1])
    >>> rank_preferences(np.array([3.0, 3.0, 1.0]))
    array([1, 1, 3])
    """
    Validator.is_type_valid(preferences, np.ndarray, "preferences")
    Validator.is_type_valid(reverse_ranking, bool, "reverse_ranking")

    values = np.asarray(preferences, dtype=float)
    if values.ndim not in (1, 2):
        raise ValueError(f"preferences should be 1D or 2D, got {values.ndim}D")

    ordered = -values if reverse_ranking else values
    return rankdata(ordered, method="min", axis=-1).astype(int)


class _WrappedMethod:
    """Callable returned by `wrap_method`; see that function for details."""

    __slots__ = ("_pass_validation", "method", "name", "reverse_ranking")

    def __init__(self, method, name, reverse_ranking, pass_validation):
        self.method = method
        self.name = name
        self.reverse_ranking = reverse_ranking
        self._pass_validation = pass_validation

    def __call__(self, matrix: np.ndarray, weights: np.ndarray, types: np.ndarray) -> np.ndarray:
        try:
            if self._pass_validation:
                preferences = self.method(matrix, weights, types, validation=False)
            else:
                preferences = self.method(matrix, weights, types)
        except Exception as err:
            raise ValueError(
                f"Method '{self.name}' raised an error when called as method(matrix, weights, types). "
                "Methods requiring extra setup (e.g. COMET) should be wrapped in a function matching "
                "the `method(matrix, weights, types)` convention - see `pysensmcda.methods`."
            ) from err
        return np.asarray(preferences, dtype=float)

    def rank(self, preferences: np.ndarray) -> np.ndarray:
        """Rank preference values using this method's ranking direction."""
        return rank_preferences(preferences, self.reverse_ranking)

    def __repr__(self):
        return f"<wrapped {self.name} (reverse_ranking={self.reverse_ranking})>"


def wrap_method(
    method: MCDAMethod,
    reverse_ranking: bool | None = None,
    name: str | None = None,
    skip_validation: bool = True,
) -> _WrappedMethod:
    """Wrap an MCDA method for use in SMAA simulations.

    The wrapper standardizes the calling convention to
    `wrapped(matrix, weights, types)`, resolves ranking direction, and provides
    a `.rank(preferences)` method.

    When supported by the wrapped method, validation is disabled to avoid repeated
    input checks during simulation and to allow sensitivity-analysis weights that
    do not sum to one.

    Parameters:
    ------------
    method: MCDAMethod
        Callable following the `method(matrix, weights, types) -> preferences` convention.
    reverse_ranking: bool or None, optional, default=None
        Explicit ranking direction. `True` means a higher preference value is better.
        When `None`, the direction is read from the method, falling back to `True`.
    name: str or None, optional, default=None
        Name used in error messages. Defaults to the method's class or function name.
    skip_validation: bool, optional, default=True
        When `True` and the callable accepts a `validation` keyword, `validation=False`
        is passed on every call. Set to `False` to keep the backend's own validation on.

    Returns:
    ---------
    callable
        Wrapper exposing `__call__(matrix, weights, types)`, `.reverse_ranking`, `.rank()`
        and `.name`.

    Example:
    ---------
    >>> from pymcdm.methods import VIKOR
    >>> wrapped = wrap_method(VIKOR())
    >>> wrapped.reverse_ranking
    False
    >>> wrapped = wrap_method(lambda matrix, weights, types: matrix @ weights, name='wsm')
    >>> wrapped.reverse_ranking
    True
    """
    Validator.is_callable(method, "method")
    if reverse_ranking is not None:
        Validator.is_type_valid(reverse_ranking, bool, "reverse_ranking")
    if name is not None:
        Validator.is_type_valid(name, str, "name")
    Validator.is_type_valid(skip_validation, bool, "skip_validation")

    if isinstance(method, _WrappedMethod) and reverse_ranking is None and name is None:
        return method

    resolved_name = name or getattr(method, "__name__", None) or type(method).__name__
    resolved_direction = is_reverse_ranking(method) if reverse_ranking is None else reverse_ranking

    pass_validation = False
    if skip_validation:
        target = method if inspect.isfunction(method) or inspect.ismethod(method) else type(method).__call__
        try:
            parameters = inspect.signature(target).parameters
            pass_validation = "validation" in parameters
        except (TypeError, ValueError):
            pass_validation = False

    return _WrappedMethod(method, resolved_name, resolved_direction, pass_validation)
