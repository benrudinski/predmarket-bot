"""Command line: pmbot scan | paper | backtest | live"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np

from .config import load_config


def _calib(args) -> dict | None:
    if not getattr(args, "calib", None):
        return None
    d = json.load(open(args.calib))
    print(f"using calibration from {args.calib}: model weight {d['pool']['w_model']:.2f}, market {d['pool']['w_market']:.2f}"
          + (f", tails df {d['tails']['df']:g} x{d['tails']['vol_mult']:.2f} vol" if d.get("tails") else ""))
    return d


def cmd_scan(args, cfg) -> None:
    """Price the open ladder right now and print model vs market. Read-only."""
    from .data.kalshi import KalshiPublic
    from .data.spot import ASSETS, Coinbase
    from .engine import open_ladders
    from .strategy.signal import Ladder, Pricer, decide

    k = KalshiPublic()
    cb = Coinbase(k.http)
    now = time.time()
    calib = _calib(args)
    for series in cfg.strategy.series:
        spot, age = cb.spot(ASSETS[series])
        _, closes = cb.candles(ASSETS[series], now - (cfg.model.lookback_min + 5) * 60, now)
        closes = np.append(closes, spot)
        ladders = open_ladders(k, series, now, args.horizon * 60)
        if not ladders:
            print(f"{series}: no open events closing in the next {args.horizon} minutes")
            continue
        event, ms = min(ladders.items(), key=lambda kv: kv[1][0].close_ts)
        tte = ms[0].close_ts - now
        lad = Ladder([m.ticker for m in ms], np.array([m.floor for m in ms]), np.array([m.yes_bid for m in ms]), np.array([m.yes_ask for m in ms]))
        pricer = Pricer(cfg.model)
        if calib:
            pricer.load_calibration(calib)
        dec = decide(pricer, cfg.strategy, lad, spot, closes, tte, now, 1000.0, 50.0, 100)
        print(f"\n{event}  spot {spot:,.2f} ({age:.0f}s old)  closes in {tte / 60:.1f} min")
        if dec is None:
            print("  no strikes with usable quotes near the money")
            continue
        print(f"  sigma {dec.sigma_step * 1e4:.2f} bp/min, tails df {dec.df:.1f}")
        print(f"  {'strike':>12} {'bid':>5} {'ask':>5} {'model':>6} {'final':>6}")
        for i, kx in enumerate(dec.ladder.strikes):
            flag = ""
            for l in dec.legs:
                if l.index == i:
                    flag = f"  <- buy {l.side.upper()} x{l.count} @ {l.price:.2f} (edge {l.edge:+.3f})"
            print(f"  {kx:>12,.2f} {dec.ladder.yes_bid[i]:>5.2f} {dec.ladder.yes_ask[i]:>5.2f} {dec.p_model[i]:>6.3f} {dec.p_final[i]:>6.3f}{flag}")


def cmd_paper(args, cfg) -> None:
    from .engine import Engine

    Engine(cfg, state_path=args.state, calib=_calib(args)).run(interval=args.interval, cycles=args.cycles)


def cmd_live(args, cfg) -> None:
    from .engine import Engine
    from .execution.kalshi_live import CONFIRM, KalshiLive

    if not args.i_accept_real_money_risk:
        sys.exit("live trading needs --i-accept-real-money-risk (and PMBOT_LIVE set); see README")
    if cfg.strategy.mode != "taker":
        sys.exit("maker mode is backtest/paper only")
    if os.environ.get("PMBOT_LIVE") != CONFIRM:
        sys.exit(f"set PMBOT_LIVE={CONFIRM} to enable live trading")
    key_id = os.environ.get("KALSHI_KEY_ID")
    key_path = os.environ.get("KALSHI_KEY_PATH")
    if not key_id or not key_path:
        sys.exit("set KALSHI_KEY_ID and KALSHI_KEY_PATH")
    Engine(cfg, state_path=args.state, broker=KalshiLive(key_id, key_path), calib=_calib(args)).run(interval=args.interval, cycles=args.cycles)


def cmd_backtest(args, cfg) -> None:
    from .backtest.report import write_report
    from .backtest.runner import run

    if args.synthetic:
        from .backtest.sim import synthetic_events

        events = synthetic_events(args.events, seed=args.seed, slope=args.slope, noise=args.noise)
        title = f"synthetic backtest ({args.events} events, market slope {args.slope})"
    else:
        from .backtest.dataset import load_events

        end = time.time() - 3600 if not args.end else time.mktime(time.strptime(args.end, "%Y-%m-%d")) - time.timezone
        start = end - args.days * 86400
        events = []
        for s in cfg.strategy.series:
            events += load_events(cfg, s, start, end)
        events.sort(key=lambda e: e.close_ts)
        title = f"{'+'.join(cfg.strategy.series)} backtest, {args.days} days to {time.strftime('%Y-%m-%d %H:%M', time.gmtime(end))} UTC"
    if not events:
        sys.exit("no events loaded")
    res = run(events, cfg)
    st = res.stats
    print(f"\n{title}")
    for k, v in st.items():
        if not k.startswith("reliability"):
            if isinstance(v, list):
                v = "[" + ", ".join(f"{x:.4f}" for x in v) + "]"
            print(f"  {k:28s} {v:.4f}" if isinstance(v, float) else f"  {k:28s} {v}")
    if res.halted:
        print("  risk halts:", *res.halted, sep="\n    ")
    out = write_report(res, args.report, title, asdict(cfg))
    print(f"\nreport: {out}")
    if args.save_calib:
        with open(args.save_calib, "w") as f:
            json.dump(res.calibration, f, indent=1)
        print(f"calibration: {args.save_calib}  (use with --calib in scan/paper/live)")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res.to_dict(), f, default=float)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="pmbot", description="Prices and trades Kalshi crypto strike ladders. Paper trading by default.")
    ap.add_argument("-c", "--config", help="TOML file with overrides (see config.example.toml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="price the next event's ladder now (read-only)")
    s.add_argument("--horizon", type=float, default=70, help="minutes ahead to look for events")
    s.add_argument("--calib", help="calibration JSON saved by `backtest --save-calib`")

    for name in ("paper", "live"):
        p = sub.add_parser(name, help="paper trade against live order books" if name == "paper" else "trade real money (needs keys and two opt-ins)")
        p.add_argument("--state", default="paper_state.json" if name == "paper" else "live_state.json")
        p.add_argument("--interval", type=float, default=30)
        p.add_argument("--cycles", type=int, default=None)
        p.add_argument("--calib", help="calibration JSON saved by `backtest --save-calib`")
        if name == "live":
            p.add_argument("--i-accept-real-money-risk", action="store_true")

    b = sub.add_parser("backtest", help="replay settled markets (or synthetic ones)")
    b.add_argument("--days", type=float, default=3)
    b.add_argument("--end", help="YYYY-MM-DD (UTC), default: now")
    b.add_argument("--synthetic", action="store_true")
    b.add_argument("--events", type=int, default=150)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--slope", type=float, default=0.75, help="synthetic market's log-odds slope (1 = efficient)")
    b.add_argument("--noise", type=float, default=0.15)
    b.add_argument("--report", default="reports/backtest.html")
    b.add_argument("--json")
    b.add_argument("--save-calib", help="write the fitted pool, tails and basis here")
    for p in (b, sub.choices["paper"], sub.choices["scan"]):
        p.add_argument("--mode", choices=["taker", "maker"], help="override strategy.mode")
        p.add_argument("--no-gate", action="store_true", help="trade even while the edge gate is closed")

    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if getattr(args, "mode", None):
        cfg.strategy.mode = args.mode
    if getattr(args, "no_gate", False):
        cfg.strategy.edge_gate = False
    {"scan": cmd_scan, "paper": cmd_paper, "live": cmd_live, "backtest": cmd_backtest}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
