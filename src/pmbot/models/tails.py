"""Fit the shape of the price distribution to how contracts actually settled.

The volatility model gives a scale, and fitting tail thickness on raw returns gives
a shape. But what matters is whether "bitcoin above K at the close" happened as
often as the model said. Fitting tail thickness on returns can make the tails too
fat for the one-hour horizon (it did: see README). So instead, walk-forward on
settled events, choose the tail thickness `df` and a volatility multiplier `m`
that maximize the likelihood of the observed settlements:

    P(above K) = 1 - T_df( log(K / S) / (m * sigma * sqrt(steps)) )

Each event counts once (its strikes share one outcome path), and the fit is
shrunk toward the prior (df_prior, m = 1) so a few events can't swing it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

DF_GRID = np.array([2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 25.0, 1000.0])
M_GRID = np.round(np.arange(0.6, 1.61, 0.05), 3)


def sf_unit(z: np.ndarray, df: float) -> np.ndarray:
    """P(Z > z) for a unit-variance Student-t (normal when df is large)."""
    if df >= 200:
        return norm.sf(z)
    return student_t.sf(z / np.sqrt((df - 2.0) / df), df)


@dataclass
class TailFit:
    df: float = 8.0
    vol_mult: float = 1.0
    n: int = 0  # events it was fit on

    def prob_above(self, x: np.ndarray, s: float | np.ndarray) -> np.ndarray:
        """x = log(K / S), s = sigma * sqrt(steps)."""
        return sf_unit(np.asarray(x, float) / (self.vol_mult * np.asarray(s, float)), self.df)

    @classmethod
    def fit(cls, x, s, y, groups, prior: "TailFit | None" = None, l2: float = 4.0, max_rows: int = 6000) -> "TailFit":
        """Grid MLE over (df, vol_mult), events weighted equally, with a penalty toward the prior.

        l2 is in units of events: the penalty is l2 * (log m)^2 + l2 * 0.05 * (log df - log df0)^2.
        """
        prior = prior or cls()
        x, s, y = (np.asarray(a, float) for a in (x, s, y))
        g = np.asarray(groups)
        _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
        w = 1.0 / cnt[inv]
        if len(y) > max_rows:  # subsample for speed; weights keep each event's total
            idx = np.random.default_rng(len(y)).choice(len(y), max_rows, replace=False)
            scale_w = w.sum() / w[idx].sum()
            x, s, y, w = x[idx], s[idx], y[idx], w[idx] * scale_w
        z = x / s
        best, best_v = (prior.df, prior.vol_mult), np.inf
        for df in DF_GRID:
            for m in M_GRID:
                p = np.clip(sf_unit(z / m, df), 1e-6, 1 - 1e-6)
                nll = -np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p)))
                pen = l2 * (np.log(m / prior.vol_mult) ** 2 + 0.05 * np.log(df / prior.df) ** 2)
                if nll + pen < best_v:
                    best, best_v = (float(df), float(m)), nll + pen
        return cls(best[0], best[1], n=len(cnt))
