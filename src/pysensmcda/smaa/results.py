# Copyright (C) 2026 Bartosz Paradowski

"""Container for simulation-based analyses in `pysensmcda`.

`SimulationResult` stores rankings and related data produced by SMAA, EORS, and
probabilistic analyses. It provides a common input for rank acceptability,
stability, and rank-reversal metrics.

Storage modes
-------------
- `'full'` stores weights, preferences, and rankings for every iteration.
- `'accumulate'` stores only rank counts and first-rank weight sums, using
  memory independent of the number of iterations.
"""

from dataclasses import dataclass, field

import numpy as np

__all__ = ["SimulationResult"]


@dataclass
class SimulationResult:
    """Store the outcome of a weight and/or criteria-space simulation.

    Attributes:
    ------------
    rank_counts: ndarray
        `(m, m)` array; `rank_counts[i, r-1]` counts iterations in which alternative `i`
        obtained rank `r`. Always present, in both storage modes.
    first_rank_weight_sums: ndarray
        `(m, n)` array; running sum of the weight vectors of iterations in which alternative
        `i` obtained the first rank. Always present. Divide by `rank_counts[:, 0]` to obtain
        central weight vectors.
    n_samples: int
        Number of iterations.
    reverse_ranking: bool
        Ranking direction; `True` means higher preferences are better.
    weights: ndarray or None
        Sampled weights with shape `(K, n)`, available in `'full'` mode only.
    preferences: ndarray or None
        Preference values with shape `(K, m)`, available in `'full'` mode only.
    rankings: ndarray or None
        Integer rankings with shape `(K, m)`, available in `'full'` mode only.
    n_ties: int
        Number of iterations containing tied ranks.
    meta: dict
        Optional simulation metadata (method name, sampler, seed, ...).

    Example:
    ---------
    >>> result.rank_acceptability().round(2)
    >>> result.to_frame().head()
    """

    rank_counts: np.ndarray
    first_rank_weight_sums: np.ndarray
    n_samples: int
    reverse_ranking: bool = True
    weights: np.ndarray | None = None
    preferences: np.ndarray | None = None
    rankings: np.ndarray | None = None
    n_ties: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def n_alternatives(self) -> int:
        return self.rank_counts.shape[0]

    @property
    def n_criteria(self) -> int:
        return self.first_rank_weight_sums.shape[1]

    @property
    def stores_history(self) -> bool:
        """`True` when per-iteration arrays are available."""
        return self.rankings is not None

    def rank_acceptability(self) -> np.ndarray:
        """`(m, m)` matrix of rank acceptability indices, `b[i, r-1]`."""
        return self.rank_counts / self.n_samples

    def require_history(self, caller: str = "this function") -> np.ndarray:
        """Return the rankings, with an actionable error when they were not stored."""
        if self.rankings is None:
            raise ValueError(
                f"{caller} needs the per-iteration rankings, but this result was produced with "
                "store='accumulate'. Re-run the simulation with store='full'."
            )
        return self.rankings

    def to_frame(self, kind: str = "rankings"):
        """Export to a `pandas.DataFrame`.

        Parameters:
        ------------
        kind: str, optional, default='rankings'
            One of `'rankings'`, `'preferences'`, `'weights'` (require `store='full'`)
            or `'rank_acceptability'` (always available).

        Returns:
        ---------
        DataFrame
            Long-form table; alternatives are columns for the per-iteration exports and
            the index for `'rank_acceptability'`.
        """
        import pandas as pd

        alternatives = [f"A{i + 1}" for i in range(self.n_alternatives)]
        if kind == "rank_acceptability":
            columns = [f"b{r + 1}" for r in range(self.n_alternatives)]
            return pd.DataFrame(self.rank_acceptability(), index=alternatives, columns=columns)
        if kind == "weights":
            if self.weights is None:
                self.require_history("to_frame(kind='weights')")
            return pd.DataFrame(self.weights, columns=[f"w{j + 1}" for j in range(self.n_criteria)])
        if kind in ("rankings", "preferences"):
            data = self.rankings if kind == "rankings" else self.preferences
            if data is None:
                self.require_history(f"to_frame(kind='{kind}')")
            return pd.DataFrame(data, columns=alternatives)
        raise ValueError(
            f"Unknown kind '{kind}'; expected one of 'rankings', 'preferences', 'weights', " "'rank_acceptability'"
        )
