"""Settings, with defaults. Override any of them from a TOML file (see config.example.toml)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path


@dataclass
class ModelConfig:
    vol_model: str = "blend"  # "blend" (EWMA + realized) or "garch" (GARCH(1,1)-t)
    vol_halflife_min: float = 30.0
    vol_long_min: int = 720
    vol_mix: float = 0.6
    lookback_min: int = 720  # minutes of spot history used for volatility
    df: float = 0.0  # tail thickness (Student-t df) of the return TO SETTLEMENT; 0 = fit from history
    avg_window_sec: float = 60.0  # settlement averaging window
    basis_events: int = 48  # past events used to estimate the index vs Coinbase basis
    calib_min_events: int = 36  # before this many settled events, use the prior pool
    calib_window_events: int = 500  # most recent events used to refit
    calib_l2: float = 8.0  # shrinkage toward the prior pool, in units of events
    tail_fit: bool = True  # fit tail thickness and a vol multiplier to settled outcomes (models/tails.py)
    tail_prior_df: float = 8.0
    tail_l2: float = 4.0
    tail_cut: float = 2.0  # |logit(market)| beyond this (price < 12c or > 88c) counts as "in the tail" for the pool
    fit_bias: bool = False  # let the pool learn a directional bias (see Pool.fit: it chases trends)
    prior_w_model: float = 0.25  # prior weight on the model; the market gets 1 - this.
    # Assume the market is mostly right until the model proves otherwise on settled events.


@dataclass
class StrategyConfig:
    series: list[str] = field(default_factory=lambda: ["KXBTCD"])
    kelly_frac: float = 0.25
    min_edge: float = 0.04  # expected profit per contract after fees, dollars (see README on why 4c)
    fee_rate: float = 0.07
    band: float = 0.015  # only strikes within ±1.5% of spot
    max_strikes: int = 20
    max_spread: float = 0.08  # skip markets wider than this
    min_price: float = 0.10  # skip longshots: their value hinges on tail shape, and a miss loses the whole stake
    max_price: float = 0.90
    # "taker": cross the spread with immediate-or-cancel orders (pays the 7% fee and the spread).
    # "maker": rest a limit bid inside the spread and wait to be hit (pays the smaller maker fee,
    # earns the spread, but only fills when the price comes to it). See README.
    mode: str = "taker"
    maker_fee_rate: float = 0.0175
    maker_min_edge: float = 0.02  # expected profit per contract at our own bid, after the maker fee
    # Edge gate: don't risk money until the pooled probability has beaten the market's on
    # hours it had not been fit on. Measured per hour, so correlated strikes count once.
    edge_gate: bool = True
    gate_min_events: int = 24  # out-of-sample hours needed before the gate can open
    gate_window_events: int = 96  # judge on the most recent hours only
    gate_confidence: float = 0.90  # P(pool beats market) needed to open, from a t-test across hours (0.75 opened on noise in testing)


@dataclass
class RiskConfig:
    max_event_frac: float = 0.02  # max cost in one event, fraction of equity (one hour is one correlated bet)
    max_total_frac: float = 0.25  # max total open cost
    daily_loss_frac: float = 0.05  # stop for the day after losing this much
    max_drawdown_frac: float = 0.20  # stop entirely past this drawdown from peak
    max_contracts_per_order: int = 500
    min_tte_sec: float = 180.0  # don't trade in the last 3 minutes
    max_tte_sec: float = 3300.0  # or more than 55 minutes out
    max_spot_age_sec: float = 20.0


@dataclass
class BacktestConfig:
    bankroll: float = 1000.0
    step_min: int = 5  # decide every 5 minutes
    max_fill_contracts: int = 250  # per leg per decision (historical depth is unknown)
    # "next": the order arrives a minute later and fills at that minute's ask if it is still <= our limit
    # (pessimistic: minute data can't show how fast quotes move). "now": fills at the quote we saw.
    fill_model: str = "next"
    refit_every: int = 12  # events between calibration refits


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)


def _apply(obj, data: dict) -> None:
    names = {f.name for f in fields(obj)}
    for k, v in data.items():
        if k not in names:
            raise KeyError(f"unknown setting {type(obj).__name__}.{k}")
        cur = getattr(obj, k)
        if is_dataclass(cur):
            _apply(cur, v)
        else:
            setattr(obj, k, v)


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    if path:
        _apply(cfg, tomllib.loads(Path(path).read_text()))
    return cfg
