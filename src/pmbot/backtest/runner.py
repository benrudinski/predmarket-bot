"""Event-driven backtest.

For each settled event, step through its last hour every few minutes, exactly as
the live engine would:

- price the ladder with the model, using only spot data up to that minute
- calibrate with a pool fit only on EARLIER events (walk-forward, no lookahead)
- size with ladder Kelly under the risk limits
- fill realistically. Taker mode: the order goes in at the ask we saw and fills
  only if the next minute's ask is still at or below that price (one minute of
  latency). Maker mode: a resting bid fills only if, before the next decision,
  the market's ask comes down to it (through it by a cent if we only joined the
  best bid, since others were ahead of us in the queue)
- trade only while the edge gate is open (learn.EdgeGate), if it is enabled
- hold to settlement, pay Kalshi's fees
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..config import Config
from ..execution.paper import PaperBroker
from ..learn import EdgeGate, History, hour_logloss_diff, refit
from ..models.calibration import Pool, brier, log_loss, reliability
from ..risk import RiskManager
from ..strategy.signal import Ladder, Pricer, decide
from .dataset import EventData


@dataclass
class Result:
    start_equity: float
    end_equity: float
    equity: list[tuple[float, float]]  # (ts, equity after each event)
    trades: list[dict]
    samples: dict[str, list]
    pool: dict
    tails: dict
    calibration: dict
    basis: float
    halted: list[str]
    n_events: int
    n_decisions: int
    gate: list[tuple[float, float, bool]] = field(default_factory=list)
    maker_orders: int = 0
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("samples")
        return d


def run(events: list[EventData], cfg: Config, log=print) -> Result:
    m, s, r, b = cfg.model, cfg.strategy, cfg.risk, cfg.backtest
    pricer = Pricer(m)
    risk = RiskManager(r)
    broker = PaperBroker(cash=b.bankroll, fee_rate=s.fee_rate)
    hist = History()  # settled samples, for walk-forward calibration
    S = {"p_model": [], "p_mkt": [], "p_final": [], "y": [], "oos": [], "g": []}
    basis_hist: list[float] = []
    equity = [(events[0].quote_ts[0] - 60 if events else 0.0, b.bankroll)]
    trades: list[dict] = []
    n_dec = 0
    gate = EdgeGate.from_config(s)
    gate_log: list[tuple[float, float, bool]] = []  # (ts, P(bot better), open) per event
    posted = 0  # maker orders placed (one per leg per decision)

    for ei, ev in enumerate(events):
        if ei % b.refit_every == 0:
            refit(pricer, hist, m)
        if basis_hist:
            pricer.basis = float(np.median(basis_hist[-m.basis_events:]))

        ev_samples = {"p_model": [], "p_mkt": [], "x": [], "s": []}
        ev_y = []
        ev_oos: list[tuple[float, float, float]] = []  # (p_final, p_mkt, y) from an already-fit pool
        trading = gate.open() or not s.edge_gate
        gate_log.append((ev.close_ts, gate.prob_better(), trading))
        for k, t in enumerate(ev.quote_ts[:-1]):
            tte = ev.close_ts - t
            if int(t) % (b.step_min * 60) or not risk.tradable_time(tte):
                continue
            si = int(np.searchsorted(ev.spot_ts, t, side="right")) - 1
            if si < 30:
                continue
            spot = float(ev.spot[si])
            closes = ev.spot[: si + 1]
            ladder = Ladder(ev.tickers, ev.strikes, ev.bids[:, k], ev.asks[:, k])
            eq = broker.equity()
            risk.update(eq, t)
            budget = risk.budget(eq, broker.event_cost(ev.event), broker.open_cost()) if trading else 0.0
            dec = decide(pricer, s, ladder, spot, closes, tte, t, eq, budget, min(b.max_fill_contracts, r.max_contracts_per_order))
            if dec is None:
                continue
            n_dec += 1
            idx = [ev.tickers.index(tk) for tk in dec.ladder.tickers]
            y = ev.results[idx]
            S["p_model"] += list(dec.p_model)
            S["p_mkt"] += list(dec.ladder.mid)
            S["p_final"] += list(dec.p_final)
            S["y"] += list(y)
            S["oos"] += [pricer.pool.n > 0] * len(y)
            S["g"] += [ei] * len(y)
            ev_samples["p_model"] += list(dec.p_model)
            ev_samples["p_mkt"] += list(dec.ladder.mid)
            ev_samples["x"] += list(dec.x)
            ev_samples["s"] += [dec.s] * len(dec.x)
            ev_y += list(y)
            if pricer.pool.n > 0:
                ev_oos += list(zip(dec.p_final, dec.ladder.mid, y))

            for leg in dec.legs:
                i = idx[leg.index]
                fee_rate = None
                if leg.maker:
                    posted += 1
                    fill = _maker_fill(ev, i, k, leg, b.step_min, r.min_tte_sec)
                    if fill is None:
                        continue
                    px, fill_ts = fill
                    fee_rate = s.maker_fee_rate
                elif b.fill_model == "now":
                    px, fill_ts = leg.price, t
                else:
                    nb, na = ev.bids[i, k + 1], ev.asks[i, k + 1]
                    nxt = na if leg.side == "yes" else 1.0 - nb
                    if not np.isfinite(nxt) or nxt > leg.price + 1e-9:
                        continue  # price moved away before the order arrived
                    px, fill_ts = round(float(nxt), 4), t + 60  # a limit IOC fills at the better price
                fills = broker.buy(fill_ts, ev.tickers[i], ev.event, leg.side, leg.count, leg.price, [(px, leg.count)], fee_rate)
                for f in fills:
                    win = (ev.results[i] == 1.0) == (leg.side == "yes")
                    trades.append(
                        {
                            "ts": f.ts,
                            "event": ev.event,
                            "ticker": f.ticker,
                            "side": f.side,
                            "maker": leg.maker,
                            "count": f.count,
                            "price": f.price,
                            "fee": f.fee,
                            "p": float(dec.p_final[leg.index]),
                            "edge": leg.edge,
                            "tte_min": tte / 60,
                            "won": bool(win),
                            "edge_at_fill": float((dec.p_final[leg.index] if leg.side == "yes" else 1 - dec.p_final[leg.index]) - f.price),
                            "pnl": f.count * (1.0 if win else 0.0) - f.count * f.price - f.fee,
                        }
                    )

        for i, tk in enumerate(ev.tickers):
            broker.settle(tk, "yes" if ev.results[i] == 1.0 else "no", ev.close_ts)
        equity.append((ev.close_ts, broker.equity()))
        risk.update(broker.equity(), ev.close_ts)

        hist.add_event(ev_samples["x"], ev_samples["s"], ev_samples["p_model"], ev_samples["p_mkt"], ev_y)
        if ev_oos:
            gate.add(hour_logloss_diff(*zip(*ev_oos)))
        ci = int(np.searchsorted(ev.spot_ts, ev.close_ts, side="right")) - 1
        if ev.settle_value and 0 <= ci < len(ev.spot):
            basis_hist.append(ev.settle_value / ev.spot[ci] - 1.0)

    res = Result(
        start_equity=b.bankroll,
        end_equity=broker.equity(),
        equity=equity,
        trades=trades,
        samples=S,
        pool={"w_model": pricer.pool.w_model, "w_market": pricer.pool.w_market, "bias": pricer.pool.bias, "w_tail": pricer.pool.w_tail, "n": pricer.pool.n},
        calibration=pricer.calibration(),
        tails={"df": pricer.tails.df, "vol_mult": pricer.tails.vol_mult, "n": pricer.tails.n} if pricer.tails else {},
        basis=pricer.basis,
        halted=risk.log,
        n_events=len(events),
        n_decisions=n_dec,
        gate=gate_log,
        maker_orders=posted,
    )
    res.stats = summarize(res)
    return res


def _maker_fill(ev: EventData, i: int, k: int, leg, step_min: int, min_tte: float) -> tuple[float, float] | None:
    """When (if ever) a resting bid placed at minute k is hit before the next decision.

    Our bid at q is hit once a seller is willing to sell at q, i.e. the market's ask for our
    side drops to q. If we improved the best bid we are first in line, so a touch is enough;
    if we only joined it, others were ahead, so the ask has to go a cent through us. Minute
    quotes miss touches inside a minute, which makes this pessimistic about fill rates, but it
    keeps the adverse selection: a bid only fills when the price moves against it."""
    q, need = leg.price, leg.price - (0.0 if leg.improved else 0.01)
    last = min(k + step_min, len(ev.quote_ts) - 1)
    for j in range(k + 1, last + 1):
        if ev.close_ts - ev.quote_ts[j] < min_tte:
            break
        a = ev.asks[i, j] if leg.side == "yes" else 1.0 - ev.bids[i, j]
        if np.isfinite(a) and a <= need + 1e-9:
            return q, float(ev.quote_ts[j])
    return None


def max_drawdown(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    peak = np.maximum.accumulate(values)
    return float(np.max((peak - values) / peak))


def summarize(res: Result) -> dict:
    eq = np.array([e for _, e in res.equity])
    ts = np.array([t for t, _ in res.equity])
    tr = res.trades
    st: dict = {
        "pnl": res.end_equity - res.start_equity,
        "return": res.end_equity / res.start_equity - 1,
        "max_drawdown": max_drawdown(eq),
        "events": res.n_events,
        "decisions": res.n_decisions,
        "fills": len(tr),
        "contracts": int(sum(t["count"] for t in tr)),
        "fees": float(sum(t["fee"] for t in tr)),
        "staked": float(sum(t["count"] * t["price"] + t["fee"] for t in tr)),
    }
    if res.gate:
        st["hours_gate_open"] = int(sum(o for _, _, o in res.gate))
    if res.maker_orders:
        st["maker_orders"] = res.maker_orders
        st["maker_fill_rate"] = len(tr) / res.maker_orders
    if tr:
        st["win_rate"] = float(np.mean([t["won"] for t in tr]))
        st["avg_edge_at_entry"] = float(np.average([t["edge"] for t in tr], weights=[t["count"] for t in tr]))
        st["realized_per_contract"] = float(sum(t["pnl"] for t in tr) / max(1, st["contracts"]))
        st["roi_on_staked"] = float(sum(t["pnl"] for t in tr) / max(1e-9, st["staked"]))
    if len(eq) > 10:
        st.update(bootstrap_pnl(np.diff(eq)))
    if len(ts) > 2:
        days = np.floor(ts / 86400)
        daily = [eq[days == d][-1] for d in np.unique(days)]
        dr = np.diff(np.concatenate([[res.start_equity], daily])) / np.concatenate([[res.start_equity], daily[:-1]])
        if len(dr) > 1 and np.std(dr) > 0:
            st["sharpe_daily_annualized"] = float(np.mean(dr) / np.std(dr, ddof=1) * np.sqrt(365))
    S = res.samples
    if S["y"]:
        y = np.array(S["y"])
        for name in ("p_mkt", "p_model", "p_final"):
            p = np.array(S[name])
            st[f"brier_{name}"] = brier(p, y)
            st[f"logloss_{name}"] = log_loss(p, y)
        oos = np.array(S["oos"], bool)
        if oos.sum() > 50:
            st["oos_samples"] = int(oos.sum())
            st["oos_logloss_market"] = log_loss(np.array(S["p_mkt"])[oos], y[oos])
            st["oos_logloss_final"] = log_loss(np.array(S["p_final"])[oos], y[oos])
            st.update(bootstrap_logloss(np.array(S["p_final"])[oos], np.array(S["p_mkt"])[oos], y[oos], np.array(S["g"])[oos]))
        st["reliability_market"] = reliability(np.array(S["p_mkt"]), y)
        st["reliability_final"] = reliability(np.array(S["p_final"]), y)
        st["reliability_model"] = reliability(np.array(S["p_model"]), y)
    return st


def _ci(draws: np.ndarray, level: float = 0.9) -> list[float]:
    a = (1 - level) / 2
    return [float(np.quantile(draws, a)), float(np.quantile(draws, 1 - a))]


def bootstrap_pnl(per_event: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """90% interval for total P&L, resampling whole hours (an hour's trades share one outcome)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_event), (n, len(per_event)))
    draws = per_event[idx].sum(axis=1)
    return {"pnl_ci90": _ci(draws), "pnl_prob_positive": float(np.mean(draws > 0))}


def bootstrap_logloss(p_bot, p_mkt, y, groups, n: int = 2000, seed: int = 0) -> dict:
    """Bot minus market log loss per sample (negative = bot more accurate), with a 90% interval
    from resampling whole hours. If the interval spans 0 the bot is not measurably better."""
    eps = 1e-6
    ll = lambda p: -(y * np.log(np.clip(p, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - p, eps, 1 - eps)))  # noqa: E731
    d = ll(np.asarray(p_bot)) - ll(np.asarray(p_mkt))
    _, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=d)
    cnts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), (n, len(sums)))
    draws = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return {"oos_logloss_diff": float(d.mean()), "oos_logloss_diff_ci90": _ci(draws), "oos_prob_bot_better": float(np.mean(draws < 0))}
