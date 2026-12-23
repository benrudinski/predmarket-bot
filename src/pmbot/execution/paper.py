"""Paper trading: fills against the real order book (walking price levels), pays real fees,
holds positions to settlement, and keeps a ledger. State can be saved and resumed."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..strategy.fees import taker_fee


@dataclass
class Fill:
    ts: float
    ticker: str
    event: str
    side: str
    count: int
    price: float
    fee: float


@dataclass
class Position:
    ticker: str
    event: str
    side: str
    count: int = 0
    cost: float = 0.0  # dollars paid incl. fees

    @property
    def key(self) -> str:
        return f"{self.ticker}:{self.side}"


@dataclass
class PaperBroker:
    cash: float
    fee_rate: float = 0.07
    positions: dict[str, Position] = field(default_factory=dict)
    fills: list[Fill] = field(default_factory=list)
    settled: list[dict] = field(default_factory=list)

    def buy(self, ts: float, ticker: str, event: str, side: str, count: int, limit: float, asks: list[tuple[float, float]], fee_rate: float | None = None) -> list[Fill]:
        """Buy up to `count` contracts at prices <= limit, consuming the ask levels in order.
        A resting bid that gets hit is a buy of one level at its own price with the maker fee_rate."""
        rate = self.fee_rate if fee_rate is None else fee_rate
        out = []
        left = count
        for price, size in asks:
            if left <= 0 or price > limit + 1e-9:
                break
            n = int(min(left, size))
            if n <= 0:
                continue
            fee = taker_fee(price, n, rate)
            cost = n * price + fee
            if cost > self.cash:
                n = int((self.cash - 0.01) // (price * (1 + rate)))
                if n <= 0:
                    break
                fee = taker_fee(price, n, rate)
                cost = n * price + fee
            self.cash -= cost
            pos = self.positions.setdefault(f"{ticker}:{side}", Position(ticker, event, side))
            pos.count += n
            pos.cost += cost
            f = Fill(ts, ticker, event, side, n, price, fee)
            self.fills.append(f)
            out.append(f)
            left -= n
        return out

    def settle(self, ticker: str, result: str, ts: float = 0.0) -> float:
        """Pay out a settled market. Returns realized P&L."""
        pnl = 0.0
        for side in ("yes", "no"):
            pos = self.positions.pop(f"{ticker}:{side}", None)
            if pos is None:
                continue
            payout = pos.count * (1.0 if side == result else 0.0)
            self.cash += payout
            pnl += payout - pos.cost
            self.settled.append({"ts": ts, "ticker": ticker, "side": side, "count": pos.count, "cost": round(pos.cost, 4), "payout": payout, "result": result})
        return pnl

    def event_cost(self, event: str) -> float:
        return sum(p.cost for p in self.positions.values() if p.event == event)

    def open_cost(self) -> float:
        return sum(p.cost for p in self.positions.values())

    def equity(self, marks: dict[str, float] | None = None) -> float:
        """Cash plus open positions, marked at `marks[ticker]` (YES probability) or at cost."""
        v = self.cash
        for p in self.positions.values():
            if marks and p.ticker in marks:
                m = marks[p.ticker]
                v += p.count * (m if p.side == "yes" else 1 - m)
            else:
                v += p.cost
        return v

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "cash": self.cash,
                    "fee_rate": self.fee_rate,
                    "positions": [asdict(p) for p in self.positions.values()],
                    "fills": [asdict(f) for f in self.fills],
                    "settled": self.settled,
                },
                indent=1,
            )
        )

    @classmethod
    def load(cls, path: str | Path) -> "PaperBroker":
        d = json.loads(Path(path).read_text())
        b = cls(cash=d["cash"], fee_rate=d.get("fee_rate", 0.07))
        for p in d["positions"]:
            pos = Position(**p)
            b.positions[pos.key] = pos
        b.fills = [Fill(**f) for f in d["fills"]]
        b.settled = d["settled"]
        return b
