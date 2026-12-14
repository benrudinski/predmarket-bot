"""The trading loop: paper by default, live only behind two explicit switches.

Every cycle it finds the open events in each series, pulls spot history and the
order books, runs the same `decide` as the backtester, and sends orders to the
broker. Finished markets are settled from Kalshi's published results.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np

from .config import Config
from .data.kalshi import KalshiPublic, Market
from .data.spot import ASSETS, Coinbase
from .execution.paper import PaperBroker
from .learn import OnlineLearner
from .risk import RiskManager
from .strategy.signal import Ladder, Pricer, decide


def open_ladders(kalshi: KalshiPublic, series: str, now: float, max_tte: float) -> dict[str, list[Market]]:
    ms = kalshi.markets(series=series, status="open", max_close_ts=now + max_tte + 120)
    ev: dict[str, list[Market]] = defaultdict(list)
    for m in ms:
        if m.strike_type in ("greater", "greater_or_equal") and m.floor:
            ev[m.event].append(m)
    return {k: sorted(v, key=lambda m: m.floor) for k, v in ev.items()}


class Engine:
    def __init__(self, cfg: Config, state_path: str | Path = "paper_state.json", broker=None, log: Callable[[str], None] = print, calib: dict | None = None) -> None:
        self.cfg = cfg
        self.kalshi = KalshiPublic()
        self.coinbase = Coinbase(self.kalshi.http)
        self.state_path = Path(state_path)
        if broker is not None:
            self.broker = broker
        elif self.state_path.exists():
            self.broker = PaperBroker.load(self.state_path)
        else:
            self.broker = PaperBroker(cash=cfg.backtest.bankroll, fee_rate=cfg.strategy.fee_rate)
        self.live = not isinstance(self.broker, PaperBroker)
        self.risk = RiskManager(cfg.risk)
        self.pricers = {s: Pricer(cfg.model) for s in cfg.strategy.series}
        for p in self.pricers.values():
            if calib:
                p.load_calibration(calib)
        self.log = log
        self.journal = self.state_path.with_suffix(".decisions.jsonl")
        # keeps learning from every hour it prices, once Kalshi publishes the result
        self.learner = OnlineLearner(cfg.model, cfg.backtest.refit_every, self.state_path.with_suffix(".learn.json"))

    def settle_finished(self) -> None:
        if self.live or not self.broker.positions:
            return
        tickers = {p.ticker for p in self.broker.positions.values()}
        events = {p.event for p in self.broker.positions.values()}
        for ev in events:
            for m in self.kalshi.markets(event=ev):
                if m.ticker in tickers and m.result in ("yes", "no"):
                    pnl = self.broker.settle(m.ticker, m.result, time.time())
                    self.log(f"settled {m.ticker} -> {m.result}  pnl {pnl:+.2f}")

    def cycle(self) -> None:
        now = time.time()
        self.settle_finished()
        if self.learner.resolve(now, self._results):
            if self.learner.maybe_refit(self.pricers.values()):
                p = next(iter(self.pricers.values()))
                self.log(f"refit on {self.learner.hist.n_events} settled hours: model weight {p.pool.w_model:.2f}, market {p.pool.w_market:.2f}"
                         + (f", tails df {p.tails.df:g} x{p.tails.vol_mult:.2f}" if p.tails else ""))
        equity = self.broker.equity() if not self.live else self.broker.balance()
        self.risk.update(equity, now)
        if self.risk.halted:
            self.log(f"halted: {self.risk.halted}")
            return
        for series in self.cfg.strategy.series:
            product = ASSETS[series]
            spot, age = self.coinbase.spot(product)
            if age > self.cfg.risk.max_spot_age_sec:
                self.log(f"{series}: spot is {age:.0f}s old, skipping")
                continue
            t_hist, closes = self.coinbase.candles(product, now - (self.cfg.model.lookback_min + 5) * 60, now)
            closes = np.append(closes, spot)
            for event, ms in open_ladders(self.kalshi, series, now, self.cfg.risk.max_tte_sec).items():
                tte = ms[0].close_ts - now
                if not self.risk.tradable_time(tte):
                    continue
                near = [m for m in ms if abs(m.floor / spot - 1) <= self.cfg.strategy.band]
                if not near:
                    continue
                books = {m.ticker: self.kalshi.orderbook(m.ticker) for m in near}
                lad = Ladder(
                    [m.ticker for m in near],
                    np.array([m.floor for m in near]),
                    np.array([books[m.ticker].best_bid("yes") for m in near]),
                    np.array([books[m.ticker].best_ask("yes") for m in near]),
                )
                spent = self.broker.event_cost(event) if not self.live else 0.0
                total = self.broker.open_cost() if not self.live else 0.0
                budget = self.risk.budget(equity, spent, total)
                dec = decide(self.pricers[series], self.cfg.strategy, lad, spot, closes, tte, now, equity, budget, self.cfg.risk.max_contracts_per_order)
                if dec is None:
                    continue
                self._journal(now, event, spot, tte, dec)
                self.learner.record(event, ms[0].close_ts, dec)
                for leg in dec.legs:
                    tk = dec.ladder.tickers[leg.index]
                    if self.live:
                        r = self.broker.buy(tk, leg.side, leg.count, leg.price)
                        self.log(f"LIVE order {tk} {leg.side} x{leg.count} @ <= {leg.price:.2f}: {r.get('order', {}).get('status')}")
                    else:
                        fills = self.broker.buy(now, tk, event, leg.side, leg.count, leg.price, books[tk].asks(leg.side))
                        for f in fills:
                            self.log(f"paper fill {tk} {f.side} x{f.count} @ {f.price:.2f} fee {f.fee:.2f}  (p={dec.p_final[leg.index]:.3f}, edge {leg.edge:+.3f})")
        if not self.live:
            self.broker.save(self.state_path)
        self.learner.save()

    def _results(self, event: str) -> dict[str, str]:
        return {m.ticker: m.result for m in self.kalshi.markets(event=event) if m.result in ("yes", "no")}

    def _journal(self, now, event, spot, tte, dec) -> None:
        row = {
            "ts": now,
            "event": event,
            "spot": spot,
            "tte": tte,
            "sigma": dec.sigma_step,
            "df": dec.df,
            "strikes": dec.ladder.strikes.tolist(),
            "bid": dec.ladder.yes_bid.tolist(),
            "ask": dec.ladder.yes_ask.tolist(),
            "p_model": np.round(dec.p_model, 4).tolist(),
            "p_final": np.round(dec.p_final, 4).tolist(),
            "orders": [(dec.ladder.tickers[l.index], l.side, l.count, l.price) for l in dec.legs],
        }
        with self.journal.open("a") as f:
            f.write(json.dumps(row) + "\n")

    def run(self, interval: float = 30.0, cycles: int | None = None) -> None:
        n = 0
        while cycles is None or n < cycles:
            t = time.time()
            try:
                self.cycle()
            except KeyboardInterrupt:
                raise
            except Exception as e:  # keep running through transient API errors
                self.log(f"cycle error: {type(e).__name__}: {e}")
            n += 1
            if cycles is None or n < cycles:
                time.sleep(max(1.0, interval - (time.time() - t)))
