"""Spot prices for the underlying (Coinbase public API)."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np

from ..util.http import Http

CB = "https://api.exchange.coinbase.com"

# Kalshi series → the Coinbase product that tracks its settlement index
ASSETS = {
    "KXBTCD": "BTC-USD",
    "KXETHD": "ETH-USD",
}


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


class Coinbase:
    def __init__(self, http: Http | None = None) -> None:
        self.http = http or Http()

    def candles(self, product: str, start_ts: float, end_ts: float, granularity: int = 60) -> tuple[np.ndarray, np.ndarray]:
        """Close prices on a regular grid. Returns (t, close) where t is the END of each bucket."""
        t0 = int(start_ts // granularity * granularity)
        t1 = int(end_ts // granularity * granularity)
        rows: dict[int, float] = {}
        step = 300 * granularity
        for a in range(t0, t1, step):
            b = min(a + step, t1)
            cache = b < time.time() - 600
            data = self.http.get(
                f"{CB}/products/{product}/candles",
                {"granularity": granularity, "start": _iso(a), "end": _iso(b)},
                cache=cache,
            )
            for ts, _lo, _hi, _op, close, _vol in data:
                if a <= ts < b:
                    rows[int(ts) + granularity] = float(close)
        if not rows:
            return np.array([]), np.array([])
        ts = np.array(sorted(rows))
        # forward-fill missing minutes so the grid is regular
        grid = np.arange(ts[0], ts[-1] + granularity, granularity)
        vals = np.array([rows.get(int(g), np.nan) for g in grid])
        for i in range(1, len(vals)):
            if np.isnan(vals[i]):
                vals[i] = vals[i - 1]
        return grid.astype(float), vals

    def spot(self, product: str) -> tuple[float, float]:
        """(price, age in seconds) from the last trade."""
        d = self.http.get(f"{CB}/products/{product}/ticker")
        t = datetime.fromisoformat(d["time"].replace("Z", "+00:00")).timestamp()
        return float(d["price"]), time.time() - t
