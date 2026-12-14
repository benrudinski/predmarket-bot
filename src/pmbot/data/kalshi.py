"""Kalshi public market data (no account needed): markets, order books, minute candles."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime

from ..util.http import Http

BASE = "https://api.elections.kalshi.com/trade-api/v2"


def _f(x, default: float = float("nan")) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def iso_ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def series_of(ticker: str) -> str:
    return ticker.split("-")[0]


@dataclass
class Market:
    ticker: str
    event: str
    series: str
    strike_type: str  # greater | greater_or_equal | less | less_or_equal | between
    floor: float | None
    cap: float | None
    open_ts: float
    close_ts: float
    status: str
    result: str  # "yes" | "no" | "" (unsettled)
    yes_bid: float
    yes_ask: float
    last: float
    volume: float
    expiration_value: float | None

    @property
    def mid(self) -> float:
        return 0.5 * (self.yes_bid + self.yes_ask)

    @property
    def strike(self) -> float:
        """A single number to sort a ladder by."""
        if self.strike_type.startswith("less"):
            return self.cap if self.cap is not None else float("nan")
        return self.floor if self.floor is not None else float("nan")

    @classmethod
    def from_api(cls, m: dict) -> "Market":
        ev = m.get("expiration_value")
        return cls(
            ticker=m["ticker"],
            event=m["event_ticker"],
            series=series_of(m["event_ticker"]),
            strike_type=m.get("strike_type", ""),
            floor=m.get("floor_strike"),
            cap=m.get("cap_strike"),
            open_ts=iso_ts(m["open_time"]),
            close_ts=iso_ts(m["close_time"]),
            status=m.get("status", ""),
            result=m.get("result", "") or "",
            yes_bid=_f(m.get("yes_bid_dollars"), 0.0),
            yes_ask=_f(m.get("yes_ask_dollars"), 1.0),
            last=_f(m.get("last_price_dollars")),
            volume=_f(m.get("volume_fp"), 0.0),
            expiration_value=_f(ev) if ev not in (None, "") else None,
        )


@dataclass
class Book:
    """Resting bids on both sides. A YES ask at p is a NO bid at 1 - p."""

    yes_bids: list[tuple[float, float]]  # (price, size), best (highest) first
    no_bids: list[tuple[float, float]]

    def asks(self, side: str) -> list[tuple[float, float]]:
        """Asks for buying `side`, best (lowest) first."""
        other = self.no_bids if side == "yes" else self.yes_bids
        return [(round(1.0 - p, 4), s) for p, s in other]

    def best_bid(self, side: str) -> float:
        bids = self.yes_bids if side == "yes" else self.no_bids
        return bids[0][0] if bids else 0.0

    def best_ask(self, side: str) -> float:
        a = self.asks(side)
        return a[0][0] if a else 1.0

    @property
    def mid(self) -> float:
        return 0.5 * (self.best_bid("yes") + self.best_ask("yes"))


@dataclass
class Quote:
    ts: float  # end of the minute
    yes_bid: float
    yes_ask: float
    volume: float


class KalshiPublic:
    def __init__(self, http: Http | None = None) -> None:
        self.http = http or Http()

    def markets(
        self,
        series: str | None = None,
        event: str | None = None,
        status: str | None = None,
        min_close_ts: float | None = None,
        max_close_ts: float | None = None,
        cache: bool = False,
    ) -> list[Market]:
        params: dict = {"limit": 1000}
        if series:
            params["series_ticker"] = series
        if event:
            params["event_ticker"] = event
        if status:
            params["status"] = status
        if min_close_ts is not None:
            params["min_close_ts"] = int(min_close_ts)
        if max_close_ts is not None:
            params["max_close_ts"] = int(max_close_ts)
        out: list[Market] = []
        cursor = None
        while True:
            p = dict(params, cursor=cursor) if cursor else params
            data = self.http.get(f"{BASE}/markets", p, cache=cache)
            out += [Market.from_api(m) for m in data.get("markets", [])]
            cursor = data.get("cursor")
            if not cursor or not data.get("markets"):
                return out

    def orderbook(self, ticker: str, depth: int = 20) -> Book:
        data = self.http.get(f"{BASE}/markets/{ticker}/orderbook", {"depth": depth})
        ob = data.get("orderbook_fp") or data.get("orderbook") or {}

        def side(key: str) -> list[tuple[float, float]]:
            levels = ob.get(f"{key}_dollars") or []
            lv = [(_f(p), _f(s)) for p, s in levels]
            return sorted(lv, key=lambda x: -x[0])

        return Book(yes_bids=side("yes"), no_bids=side("no"))

    def candles(self, ticker: str, start_ts: float, end_ts: float, interval: int = 1, cache: bool | None = None) -> list[Quote]:
        """Minute (or hourly) bid/ask candles. Cached by default once the window has closed."""
        if cache is None:
            cache = end_ts < time.time() - 300
        params = {"start_ts": int(start_ts), "end_ts": int(end_ts), "period_interval": interval}
        data = self.http.get(f"{BASE}/series/{series_of(ticker)}/markets/{ticker}/candlesticks", params, cache=cache)
        out = []
        for c in data.get("candlesticks", []):
            b = _f((c.get("yes_bid") or {}).get("close_dollars"))
            a = _f((c.get("yes_ask") or {}).get("close_dollars"))
            if b == b and a == a:  # not NaN
                out.append(Quote(ts=float(c["end_period_ts"]), yes_bid=b, yes_ask=a, volume=_f(c.get("volume_fp"), 0.0)))
        return out
