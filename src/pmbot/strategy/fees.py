"""Kalshi trading fees.

Taker fee for an order of C contracts at price P (dollars): ceil_to_cent(rate * C * P * (1 - P)).
The general rate is 0.07; it is a parameter because some series differ. Resting
(maker) orders that get filled pay the same formula at a lower rate, 0.0175, on the
markets that charge makers at all; the bot assumes they always do.
"""

from __future__ import annotations

import math


def taker_fee(price: float, count: float, rate: float = 0.07) -> float:
    if count <= 0:
        return 0.0
    raw = rate * count * price * (1.0 - price)
    return math.ceil(round(raw * 100, 6)) / 100.0


def fee_per_contract(price: float, rate: float = 0.07) -> float:
    """Smooth per-contract approximation, for optimizers (the real fee rounds up per order)."""
    return rate * price * (1.0 - price)
