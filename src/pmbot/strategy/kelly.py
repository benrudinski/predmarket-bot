"""Position sizing.

All strikes in one event settle on the same number, so their outcomes are
perfectly dependent: sizing each contract with its own Kelly bet would
over-bet badly. `ladder_kelly` sizes the whole ladder at once by maximizing
expected log wealth over the outcome states (which interval the settlement
price lands in), then scales the optimum by a Kelly fraction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .fees import fee_per_contract


def kelly_binary(p: float, price: float) -> float:
    """Full-Kelly bankroll fraction for buying a $1 contract at `price` with win prob p."""
    if price <= 0 or price >= 1:
        return 0.0
    return max(0.0, (p - price) / (1.0 - price))


@dataclass
class Leg:
    index: int  # strike index in the ladder
    side: str  # "yes" | "no"
    price: float  # ask paid per contract
    edge: float  # expected profit per contract after fees
    count: int = 0
    maker: bool = False  # a resting bid (price = our bid) rather than a take at the ask
    improved: bool = False  # the bid is a cent above the best bid, so it is first in the queue


def candidate_legs(p_above: np.ndarray, yes_ask: np.ndarray, no_ask: np.ndarray, fee_rate: float, min_edge: float, min_price: float = 0.03, max_price: float = 0.97) -> list[Leg]:
    legs = []
    for i, p in enumerate(p_above):
        for side, price, pw in (("yes", yes_ask[i], p), ("no", no_ask[i], 1.0 - p)):
            if not (min_price <= price <= max_price):
                continue
            e = pw - price - fee_per_contract(price, fee_rate)
            if e >= min_edge:
                legs.append(Leg(i, side, float(price), float(e)))
    return legs


def maker_legs(p_above: np.ndarray, yes_bid: np.ndarray, yes_ask: np.ndarray, fee_rate: float, min_edge: float, min_price: float = 0.03, max_price: float = 0.97) -> list[Leg]:
    """Resting bids worth posting: one per strike and side, a cent above the best bid when the
    spread leaves room (so we are first in line), otherwise joining it. A bid below the best
    bid would rarely fill, so it is not considered. Edge is measured at our own price."""
    legs = []
    for i, p in enumerate(p_above):
        b, a = float(yes_bid[i]), float(yes_ask[i])
        for side, bid, ask, pw in (("yes", b, a, p), ("no", 1.0 - a, 1.0 - b, 1.0 - p)):
            improve = ask - bid >= 0.02 - 1e-9
            q = round(bid + 0.01, 2) if improve else round(bid, 2)
            if not (min_price <= q <= max_price) or q >= ask - 1e-9:
                continue
            e = pw - q - fee_per_contract(q, fee_rate)
            if e >= min_edge:
                legs.append(Leg(i, side, q, float(e), maker=True, improved=improve))
    return legs


def ladder_kelly(
    p_above: np.ndarray,
    legs: list[Leg],
    bankroll: float,
    budget: float,
    kelly_frac: float = 0.25,
    fee_rate: float = 0.07,
    max_count: np.ndarray | int | None = None,
) -> list[Leg]:
    """Size `legs` jointly. p_above[i] = P(settle > K_i) for strikes sorted ascending.

    budget: max dollars to spend on this ladder now. Returns legs with integer counts (zeros dropped).
    """
    if not legs or bankroll <= 0 or budget <= 0:
        return []
    n = len(p_above)
    pa = np.concatenate([[1.0], np.clip(p_above, 0, 1), [0.0]])
    q = np.clip(pa[:-1] - pa[1:], 0, None)  # state j: settle between K_j and K_{j+1}
    q = q / q.sum()
    states = np.arange(n + 1)

    cost = np.array([lg.price + fee_per_contract(lg.price, fee_rate) for lg in legs])
    # payoff per contract in each state: YES on strike i wins if state > i
    pay = np.array([(states > lg.index).astype(float) if lg.side == "yes" else (states <= lg.index).astype(float) for lg in legs])
    R = pay / cost[:, None] - 1.0  # return per dollar staked, per state

    budget_frac = min(budget / bankroll, 0.99)
    cap = np.full(len(legs), budget_frac)
    if max_count is not None:
        cap = np.minimum(cap, np.asarray(max_count, float) * cost / bankroll)

    def f(y):
        g = 1.0 + R.T @ y
        g = np.maximum(g, 1e-12)
        val = -np.sum(q * np.log(g))
        grad = -(R @ (q / g))
        return val, grad

    cons = [{"type": "ineq", "fun": lambda y: budget_frac - y.sum(), "jac": lambda y: -np.ones_like(y)}]
    y0 = np.full(len(legs), min(budget_frac, 0.01) / len(legs))
    res = minimize(f, y0, jac=True, method="SLSQP", bounds=[(0, c) for c in cap], constraints=cons, options={"maxiter": 300, "ftol": 1e-12})
    y = np.clip(res.x, 0, cap) * kelly_frac
    out = []
    for lg, yi, c in zip(legs, y, cost):
        cnt = int(np.floor(yi * bankroll / c))
        if cnt > 0:
            out.append(Leg(lg.index, lg.side, lg.price, lg.edge, cnt, lg.maker, lg.improved))
    return out
