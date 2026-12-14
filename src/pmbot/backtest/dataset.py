"""Historical data for backtests: settled Kalshi events with minute quotes, plus spot history."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..config import Config
from ..data.kalshi import KalshiPublic
from ..data.spot import ASSETS, Coinbase


@dataclass
class EventData:
    event: str
    series: str
    open_ts: float
    close_ts: float
    tickers: list[str]
    strikes: np.ndarray  # ascending
    results: np.ndarray  # 1 = YES, 0 = NO
    quote_ts: np.ndarray  # minute grid (end of minute), covering the trading window
    bids: np.ndarray  # [strike, minute] YES bid, NaN if no quote
    asks: np.ndarray
    spot_ts: np.ndarray  # minute grid incl. lookback
    spot: np.ndarray
    settle_value: float | None  # the official index value at settlement


def load_events(
    cfg: Config,
    series: str,
    start_ts: float,
    end_ts: float,
    kalshi: KalshiPublic | None = None,
    coinbase: Coinbase | None = None,
    min_volume: float = 1000.0,
    progress: Callable[[str], None] = print,
) -> list[EventData]:
    kalshi = kalshi or KalshiPublic()
    coinbase = coinbase or Coinbase(kalshi.http)
    product = ASSETS[series]
    m, s, r = cfg.model, cfg.strategy, cfg.risk

    markets = kalshi.markets(series=series, status="settled", min_close_ts=start_ts, max_close_ts=end_ts, cache=end_ts < time.time() - 900)
    by_event = defaultdict(list)
    for mk in markets:
        if mk.strike_type in ("greater", "greater_or_equal") and mk.result in ("yes", "no") and mk.floor:
            by_event[mk.event].append(mk)
    events = sorted(by_event.values(), key=lambda ms: ms[0].close_ts)
    progress(f"{series}: {len(events)} settled events between {time.strftime('%Y-%m-%d %H:%M', time.gmtime(start_ts))} and {time.strftime('%Y-%m-%d %H:%M', time.gmtime(end_ts))} UTC")

    out: list[EventData] = []
    for n, ms in enumerate(events, 1):
        if sum(x.volume for x in ms) < min_volume:
            continue
        close = ms[0].close_ts
        t0 = max(ms[0].open_ts, close - r.max_tte_sec)
        t0 = float(np.ceil(t0 / 60) * 60)
        sp_t, sp = coinbase.candles(product, t0 - m.lookback_min * 60 - 120, close + 60)
        if len(sp) < 30:
            continue
        s0 = float(sp[np.searchsorted(sp_t, t0, side="right") - 1])
        near = sorted((x for x in ms if abs(x.floor / s0 - 1) <= s.band * 1.5), key=lambda x: abs(x.floor / s0 - 1))
        near = sorted(near[: s.max_strikes + 4], key=lambda x: x.floor)
        if len(near) < 3:
            continue
        grid = np.arange(t0 + 60, close + 1, 60.0)
        bids = np.full((len(near), len(grid)), np.nan)
        asks = np.full_like(bids, np.nan)
        for i, mk in enumerate(near):
            for q in kalshi.candles(mk.ticker, t0, close, 1):
                j = int(round((q.ts - grid[0]) / 60))
                if 0 <= j < len(grid):
                    bids[i, j], asks[i, j] = q.yes_bid, q.yes_ask
        out.append(
            EventData(
                event=ms[0].event,
                series=series,
                open_ts=ms[0].open_ts,
                close_ts=close,
                tickers=[x.ticker for x in near],
                strikes=np.array([x.floor for x in near]),
                results=np.array([1.0 if x.result == "yes" else 0.0 for x in near]),
                quote_ts=grid,
                bids=bids,
                asks=asks,
                spot_ts=sp_t,
                spot=sp,
                settle_value=ms[0].expiration_value,
            )
        )
        if n % 6 == 0 or n == len(events):
            progress(f"  loaded {n}/{len(events)} events ({kalshi.http.calls} requests, {kalshi.http.cache_hits} from cache)")
    return out
