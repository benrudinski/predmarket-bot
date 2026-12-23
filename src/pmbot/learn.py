"""Walk-forward learning, shared by the backtester and the paper/live engine.

Every priced quote is remembered with what the model saw (x = log(K / spot),
s = the return scale to settlement, the model and market probabilities). When the
hour settles, each quote gets its outcome. Every `refit_every` settled hours the
pricer refits its tail shape and its model/market blend on the most recent
settled hours only, so nothing ever learns from the future.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import ModelConfig, StrategyConfig
from .models.calibration import Pool
from .models.tails import TailFit

FIELDS = ("x", "s", "p_model", "p_mkt", "y", "g")


@dataclass
class History:
    """Settled samples, one row per priced quote; g is a settled-hour counter."""

    rows: dict[str, list] = field(default_factory=lambda: {k: [] for k in FIELDS})
    n_events: int = 0

    def add_event(self, x, s, p_model, p_mkt, y) -> None:
        n = len(y)
        for k, v in (("x", x), ("s", s), ("p_model", p_model), ("p_mkt", p_mkt), ("y", y)):
            self.rows[k] += [float(a) for a in v]
        self.rows["g"] += [self.n_events] * n
        self.n_events += 1

    def window(self, last_events: int) -> dict[str, np.ndarray]:
        g = np.array(self.rows["g"])
        keep = g >= self.n_events - last_events
        return {k: np.array(v)[keep] for k, v in self.rows.items()}


def hour_logloss_diff(p_bot, p_mkt, y) -> float:
    """Mean log loss of the bot minus the market's over one hour's quotes (negative = bot better)."""
    eps = 1e-6
    p_bot, p_mkt, y = (np.clip(np.asarray(a, float), eps, 1 - eps) for a in (p_bot, p_mkt, y))
    ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))  # noqa: E731
    return float(np.mean(ll(p_bot) - ll(p_mkt)))


@dataclass
class EdgeGate:
    """Keeps the bot out of the market until it has shown, on hours it had not been fit on,
    that its pooled probability is more accurate than the market's own price.

    Each settled hour contributes one number (bot minus market log loss, averaged over the
    hour's quotes), so one hour's correlated strikes count once. The gate opens when a
    one-sided t-test across the recent hours puts P(bot better) above `confidence`, and
    closes again as soon as the record slips. This is what the real-data backtests asked for:
    the bot was never measurably better than the hourly bitcoin market, so it shouldn't bet.
    """

    min_events: int = 24
    window: int = 96
    confidence: float = 0.90
    diffs: list[float] = field(default_factory=list)

    @classmethod
    def from_config(cls, s: StrategyConfig) -> "EdgeGate":
        return cls(s.gate_min_events, s.gate_window_events, s.gate_confidence)

    def add(self, diff: float) -> None:
        if math.isfinite(diff):
            self.diffs.append(float(diff))

    def prob_better(self) -> float:
        d = np.array(self.diffs[-self.window:])
        if len(d) < 2:
            return 0.5
        se = d.std(ddof=1) / math.sqrt(len(d))
        if se == 0:
            return 1.0 if d.mean() < 0 else 0.0
        return 0.5 * (1 + math.erf(-d.mean() / se / math.sqrt(2)))  # Normal CDF of -t

    def open(self) -> bool:
        return len(self.diffs) >= self.min_events and self.prob_better() >= self.confidence


def refit(pricer, hist: History, m: ModelConfig) -> bool:
    """Refit the pricer's tails and pool on recent settled hours. Returns False if too few yet."""
    if hist.n_events < m.calib_min_events:
        return False
    h = hist.window(m.calib_window_events)
    if not len(h["y"]):
        return False
    p_model = h["p_model"]
    if m.tail_fit:
        pricer.tails = TailFit.fit(h["x"], h["s"], h["y"], h["g"], prior=TailFit(m.tail_prior_df, 1.0), l2=m.tail_l2)
        p_model = pricer.tails.prob_above(h["x"], h["s"])  # what the refit model would have said
    pricer.pool = Pool.fit(p_model, h["p_mkt"], h["y"], groups=h["g"], l2=m.calib_l2, prior=pricer.prior, fit_bias=m.fit_bias)
    return True


class OnlineLearner:
    """For the live/paper engine: remembers quotes per open hour, labels them once
    Kalshi publishes results, and refits as hours settle. State survives restarts."""

    def __init__(self, m: ModelConfig, refit_every: int, path: str | Path | None = None, gate: EdgeGate | None = None) -> None:
        self.m = m
        self.gate = gate or EdgeGate()
        self.refit_every = refit_every
        self.path = Path(path) if path else None
        self.hist = History()
        self.pending: dict[str, dict] = {}  # event -> {"close_ts", "rows": [[ticker, x, s, p_model, p_mkt], ...]}
        self.since_refit = 0
        if self.path and self.path.exists():
            d = json.loads(self.path.read_text())
            self.hist.rows, self.hist.n_events = d["rows"], d["n_events"]
            self.pending, self.since_refit = d["pending"], d.get("since_refit", 0)
            self.gate.diffs = d.get("gate_diffs", [])

    def record(self, event: str, close_ts: float, dec, oos: bool = False) -> None:
        """oos: the pool that made dec.p_final was fit before this hour, so it counts for the gate."""
        ev = self.pending.setdefault(event, {"close_ts": close_ts, "rows": []})
        pf = getattr(dec, "p_final", None)
        for i, tk in enumerate(dec.ladder.tickers):
            ev["rows"].append([tk, float(dec.x[i]), float(dec.s), float(dec.p_model[i]), float(dec.ladder.mid[i]),
                               float(pf[i]) if oos and pf is not None else None])

    def resolve(self, now: float, results_for) -> int:
        """results_for(event) -> {ticker: "yes"/"no"}. Labels finished hours; returns how many settled."""
        done = 0
        for event in [e for e, v in self.pending.items() if now > v["close_ts"] + 120]:
            res = results_for(event)
            rows = [r for r in self.pending[event]["rows"] if res.get(r[0]) in ("yes", "no")]
            if rows or now > self.pending[event]["close_ts"] + 86400:
                if rows:
                    _, x, s, pm, pk = zip(*(r[:5] for r in rows))
                    y = [1.0 if res[r[0]] == "yes" else 0.0 for r in rows]
                    self.hist.add_event(x, s, pm, pk, y)
                    scored = [(r[5], r[4], yy) for r, yy in zip(rows, y) if len(r) > 5 and r[5] is not None]
                    if scored:
                        self.gate.add(hour_logloss_diff(*zip(*scored)))
                    done += 1
                del self.pending[event]
        self.since_refit += done
        return done

    def maybe_refit(self, pricers) -> bool:
        pricers = list(pricers)
        first = self.hist.n_events >= self.m.calib_min_events and all(p.pool.n == 0 for p in pricers)
        if not first and self.since_refit < self.refit_every:
            return False
        ok = False
        for p in pricers:
            ok = refit(p, self.hist, self.m) or ok
        if ok:
            self.since_refit = 0
        return ok

    def save(self) -> None:
        if self.path:
            self.path.write_text(json.dumps({"rows": self.hist.rows, "n_events": self.hist.n_events, "pending": self.pending, "since_refit": self.since_refit, "gate_diffs": self.gate.diffs}))
