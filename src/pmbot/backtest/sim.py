"""Synthetic events with a known truth, for tests and offline demos.

Spot follows a random walk whose volatility changes from hour to hour (a
lognormal regime per hour, which is what makes real returns fat-tailed over
longer windows). Within an hour the volatility is known to the simulator, so the
true probability of every contract is exact. The 'market' quotes that truth
distorted by a slope on the log-odds (slope < 1 gives the classic
favourite-longshot bias) plus noise and a spread. The bot never sees the true
volatility; it has to estimate it. If it works, it should profit when the market
is distorted and mostly stay out when it isn't.
"""

from __future__ import annotations

import numpy as np

from ..models.calibration import logit, sigmoid
from ..models.pricing import prob_above
from .dataset import EventData


def synthetic_events(
    n_events: int = 120,
    seed: int = 0,
    sigma: float = 0.0009,  # typical per-minute log-return sigma
    vol_of_vol: float = 0.35,  # dispersion of the hourly volatility regime (lognormal)
    slope: float = 0.8,  # market log-odds = slope * true log-odds
    noise: float = 0.15,  # log-odds noise in quotes
    spread: float = 0.02,
    n_strikes: int = 15,
    lookback: int = 720,
    window: int = 55,
    start_ts: float = 1_790_000_000.0,
) -> list[EventData]:
    rng = np.random.default_rng(seed)
    out = []
    price = 50_000.0
    t = float(int(start_ts // 3600) * 3600)
    hist_t, hist_p = [], []
    hour_sigma: dict[int, float] = {}

    def sig_at(ts: float) -> float:
        h = int(ts // 3600)
        if h not in hour_sigma:
            hour_sigma[h] = sigma * float(np.exp(vol_of_vol * rng.standard_normal() - vol_of_vol**2 / 2))
        return hour_sigma[h]

    for e in range(n_events):
        close = t + 3600
        t0 = close - window * 60
        # extend the spot path minute by minute up to the close
        cur = (hist_t[-1] if hist_t else t0 - lookback * 60)
        while cur < close:
            cur += 60
            price *= float(np.exp(sig_at(cur - 1) * rng.standard_normal()))
            hist_t.append(cur)
            hist_p.append(price)
        sp_t = np.array(hist_t)
        sp = np.array(hist_p)
        s0 = sp[np.searchsorted(sp_t, t0, side="right") - 1]
        step = s0 * 0.0012
        strikes = np.round(s0 / 50) * 50 + step * (np.arange(n_strikes) - n_strikes // 2)
        settle = sp[np.searchsorted(sp_t, close, side="right") - 1]
        results = (settle > strikes).astype(float)
        grid = np.arange(t0 + 60, close + 1, 60.0)
        bids = np.empty((n_strikes, len(grid)))
        asks = np.empty_like(bids)
        for j, g in enumerate(grid):
            sg = sp[np.searchsorted(sp_t, g, side="right") - 1]
            # the event's hour has one volatility, so the truth is exactly normal in log space
            pt = prob_above(sg, strikes, sig_at(close - 1), (close - g) / 60, df=1000.0)
            mid = sigmoid(slope * logit(pt) + noise * rng.standard_normal(n_strikes))
            b = np.clip(np.floor((mid - spread / 2) * 100) / 100, 0.0, 0.98)
            bids[:, j] = b
            asks[:, j] = np.clip(b + spread, 0.01, 1.0)
        out.append(
            EventData(
                event=f"SIM-{e:04d}",
                series="SIM",
                open_ts=t,
                close_ts=close,
                tickers=[f"SIM-{e:04d}-T{k:.0f}" for k in strikes],
                strikes=strikes,
                results=results,
                quote_ts=grid,
                bids=bids,
                asks=asks,
                spot_ts=sp_t.copy(),
                spot=sp.copy(),
                settle_value=float(settle),
            )
        )
        t = close
    return out
