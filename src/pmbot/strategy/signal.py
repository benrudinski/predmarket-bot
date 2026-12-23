"""From market data to sized orders, for one event's strike ladder.

Shared by the backtester and the live/paper engine so both run exactly the same logic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import ModelConfig, StrategyConfig
from ..models.calibration import Pool, monotone_decreasing
from ..models.pricing import effective_steps, prob_above
from ..models.tails import TailFit
from ..models.vol import Garch11T, blended_sigma, fit_t_df, horizon_df, log_returns
from .kelly import Leg, candidate_legs, ladder_kelly, maker_legs


@dataclass
class Ladder:
    """One event's 'above K' contracts, sorted by strike."""

    tickers: list[str]
    strikes: np.ndarray
    yes_bid: np.ndarray
    yes_ask: np.ndarray

    @property
    def mid(self) -> np.ndarray:
        return 0.5 * (self.yes_bid + self.yes_ask)

    @property
    def no_ask(self) -> np.ndarray:
        return 1.0 - self.yes_bid

    def select(self, idx) -> "Ladder":
        idx = list(idx)
        return Ladder([self.tickers[i] for i in idx], self.strikes[idx], self.yes_bid[idx], self.yes_ask[idx])


@dataclass
class Decision:
    ladder: Ladder
    p_model: np.ndarray
    p_final: np.ndarray
    legs: list[Leg]
    sigma_step: float
    df: float
    x: np.ndarray  # log(K / adjusted spot), per strike
    s: float  # sigma * sqrt(effective steps): the return scale to settlement


class Pricer:
    def __init__(self, mcfg: ModelConfig) -> None:
        self.m = mcfg
        self.prior = Pool(mcfg.prior_w_model, 1.0 - mcfg.prior_w_model, 0.0, 0.0, mcfg.tail_cut)
        self.pool = self.prior
        self.basis = 0.0  # settlement index / Coinbase - 1
        self._garch: Garch11T | None = None
        self._garch_ts = -1e18
        self._df: float | None = None
        self._df_ts = -1e18
        self._step_nu: float | None = None  # tail thickness of one-minute returns
        self._step_nu_ts = -1e18
        self.tails: TailFit | None = None  # set once fit on settled events; overrides df and scales sigma

    def vol(self, closes: np.ndarray, now: float, steps: float) -> tuple[float, float]:
        """(per-minute sigma over the next `steps` minutes, tail df) from minute closes up to now."""
        r = log_returns(closes[-(self.m.lookback_min + 1):])
        r = r[np.isfinite(r)]
        if self.m.df > 0:
            df = self.m.df
        else:
            if self._df is None or now - self._df_ts > 3600:
                self._df, self._df_ts = horizon_df(r), now
            df = self._df
        if self.m.vol_model == "garch" and len(r) > 100:
            if self._garch is None or now - self._garch_ts > 1800:  # refit parameters every 30 min
                self._garch, self._garch_ts = Garch11T.fit(r), now
            return self._garch.refilter(r).sigma_per_step(steps), df
        if self._step_nu is None or now - self._step_nu_ts > 3600:
            self._step_nu, self._step_nu_ts = max(2.5, fit_t_df(r)), now
        return blended_sigma(r, self.m.vol_halflife_min, self.m.vol_long_min, self.m.vol_mix, step_nu=self._step_nu), df

    def probs(self, spot: float, strikes: np.ndarray, seconds_to_close: float, closes: np.ndarray, now: float) -> tuple[np.ndarray, float, float, np.ndarray, float]:
        steps = effective_steps(seconds_to_close / 60.0, self.m.avg_window_sec / 60.0)
        sigma, df = self.vol(closes, now, steps)
        x = np.log(np.asarray(strikes, float) / (spot * (1.0 + self.basis)))
        s = sigma * np.sqrt(steps)
        if self.tails is not None and self.tails.n > 0:
            return self.tails.prob_above(x, s), sigma, self.tails.df, x, s
        p = prob_above(spot * (1.0 + self.basis), strikes, sigma, steps, df)
        return p, sigma, df, x, s

    def calibration(self) -> dict:
        """What the pricer has learned from settled events, as plain JSON."""
        from dataclasses import asdict

        return {
            "pool": asdict(self.pool),
            "tails": asdict(self.tails) if self.tails else None,
            "basis": self.basis,
        }

    def load_calibration(self, d: dict) -> None:
        self.pool = Pool(**d["pool"])
        self.tails = TailFit(**d["tails"]) if d.get("tails") else None
        self.basis = float(d.get("basis", 0.0))

    def final(self, p_model: np.ndarray, p_market: np.ndarray) -> np.ndarray:
        return monotone_decreasing(self.pool(p_model, p_market))


def decide(
    pricer: Pricer,
    scfg: StrategyConfig,
    ladder: Ladder,
    spot: float,
    closes: np.ndarray,
    seconds_to_close: float,
    now: float,
    equity: float,
    budget: float,
    max_count: int,
) -> Decision | None:
    keep = [
        i
        for i, (k, b, a) in enumerate(zip(ladder.strikes, ladder.yes_bid, ladder.yes_ask))
        if abs(k / spot - 1) <= scfg.band and 0 <= b < a <= 1 and a - b <= scfg.max_spread
    ]
    if not keep:
        return None
    keep = sorted(keep, key=lambda i: abs(ladder.strikes[i] / spot - 1))[: scfg.max_strikes]
    lad = ladder.select(sorted(keep, key=lambda i: ladder.strikes[i]))
    p_model, sigma, df, x, sc = pricer.probs(spot, lad.strikes, seconds_to_close, closes, now)
    p_final = pricer.final(p_model, lad.mid)
    if scfg.mode == "maker":
        rate = scfg.maker_fee_rate
        legs = maker_legs(p_final, lad.yes_bid, lad.yes_ask, rate, scfg.maker_min_edge, scfg.min_price, scfg.max_price)
    elif scfg.mode == "taker":
        rate = scfg.fee_rate
        legs = candidate_legs(p_final, lad.yes_ask, lad.no_ask, rate, scfg.min_edge, scfg.min_price, scfg.max_price)
    else:
        raise ValueError(f"strategy.mode must be 'taker' or 'maker', not {scfg.mode!r}")
    sized = ladder_kelly(p_final, legs, equity, budget, scfg.kelly_frac, rate, max_count) if legs and budget > 0 else []
    return Decision(lad, p_model, p_final, sized, sigma, df, x, sc)
