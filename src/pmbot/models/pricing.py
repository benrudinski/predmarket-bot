"""Probability that a price-threshold contract settles YES.

The log return to settlement is modelled as fat-tailed (Student-t, scaled to the
forecast variance). Kalshi's crypto contracts settle on the AVERAGE of the index
over the last 60 seconds, not the final print; averaging over the last w seconds
of a random walk removes 2w/3 of variance from those seconds, so the effective
horizon is tau - 2w/3.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import t as student_t


def effective_steps(steps_to_close: float, avg_window_steps: float) -> float:
    w = min(avg_window_steps, steps_to_close)
    return max(steps_to_close - 2.0 * w / 3.0, 1e-6)


def prob_above(spot: float, strikes: np.ndarray, sigma_step: float, steps: float, df: float = 5.0, drift: float = 0.0) -> np.ndarray:
    """P(S_T > K) for each K. sigma_step is per-step log-return sigma, steps the (effective) horizon."""
    K = np.asarray(strikes, float)
    s = sigma_step * np.sqrt(max(steps, 1e-9))
    if s <= 0:
        return (spot > K).astype(float)
    z = (np.log(K / spot) - drift) / s
    if df >= 200:
        from scipy.stats import norm

        return norm.sf(z)
    scale = np.sqrt((df - 2.0) / df)  # unit-variance t
    return student_t.sf(z / scale, df)


def prob_settle(
    strike_type: str,
    floor: float | None,
    cap: float | None,
    spot: float,
    sigma_step: float,
    steps: float,
    df: float = 5.0,
    drift: float = 0.0,
) -> float:
    """YES probability for one Kalshi strike type."""
    up = lambda k: float(prob_above(spot, np.array([k]), sigma_step, steps, df, drift)[0])  # noqa: E731
    if strike_type in ("greater", "greater_or_equal"):
        return up(floor)
    if strike_type in ("less", "less_or_equal"):
        return 1.0 - up(cap)
    if strike_type == "between":
        return max(0.0, up(floor) - up(cap))
    raise ValueError(f"unsupported strike type {strike_type!r}")
