"""Turning a model probability into one worth betting on.

`Pool` combines the model and the market in log-odds space:

    logit(p) = w_model * logit(p_model) + w_market * logit(p_market) + bias

and is fit by penalized logistic regression on past (model, market, outcome)
samples. If the model adds nothing, w_model goes to 0 and the bot stops trading;
if the market is biased (e.g. favourite-longshot), the weights capture it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


@dataclass
class Pool:
    """Log-odds pool of the model and the market:

        z = w_model * Lm + w_market * Lk + bias + w_tail * T * (Lm - Lk)

    where Lm, Lk are the model and market log-odds and T = 1 when the market is in
    the tails (|Lk| > tail_cut, i.e. priced under ~12c or over ~88c). w_tail < 0
    moves weight from the model to the market in the tails, where a wrong guess
    about tail thickness does the most damage; w_tail > 0 does the opposite.
    """

    w_model: float = 0.5
    w_market: float = 0.5
    bias: float = 0.0
    w_tail: float = 0.0
    tail_cut: float = 2.0
    n: int = 0  # events (or samples, if ungrouped) it was fit on

    def _X(self, p_model, p_market):
        lm, lk = logit(p_model), logit(p_market)
        t = (np.abs(lk) > self.tail_cut).astype(float)
        return np.column_stack([lm, lk, np.ones_like(lm), t * (lm - lk)])

    def __call__(self, p_model, p_market):
        lm = np.atleast_1d(np.asarray(p_model, float))
        X = self._X(lm, np.broadcast_to(np.asarray(p_market, float), lm.shape))
        out = sigmoid(X @ np.array([self.w_model, self.w_market, self.bias, self.w_tail]))
        return out if np.ndim(p_model) else float(out[0])

    @classmethod
    def fit(cls, p_model, p_market, y, groups=None, l2: float = 2.0, prior: "Pool | None" = None, fit_bias: bool = False) -> "Pool":
        """Penalized MLE, shrunk toward `prior` (default: a 50/50 pool).

        Samples from one event share a single outcome path, so they are far from
        independent. `groups` (an event id per sample) reweights each event to a
        total weight of 1: the fit then counts events, not rows, and the penalty
        is on the same scale. Weights are kept non-negative and bounded; the
        model's tail weight (w_model + w_tail) is kept in [0, 2] too.

        The bias is held at the prior's value unless fit_bias=True. A bias says
        "YES settles more (or less) often than anyone prices it": over an hour that
        is a bet on bitcoin's direction. Consecutive hours share a trend, so a
        fitted bias mostly learns last week's trend and keeps betting on it (this
        is what lost money in the December backtest; see README).
        """
        prior = prior or cls()
        X = prior._X(np.asarray(p_model, float), np.asarray(p_market, float))
        y = np.asarray(y, float)
        if groups is None:
            w = np.full(len(y), 1.0)
        else:
            _, inv, cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
            w = 1.0 / cnt[inv]
        th0 = np.array([prior.w_model, prior.w_market, prior.bias, prior.w_tail])

        def f(th):
            z = X @ th
            ll = np.sum(w * (y * z - np.logaddexp(0, z)))
            p = sigmoid(z)
            val = -ll + 0.5 * l2 * np.sum((th - th0) ** 2)
            grad = -(X.T @ (w * (y - p))) + l2 * (th - th0)
            return val, grad

        cons = [{"type": "ineq", "fun": lambda th: th[0] + th[3]}, {"type": "ineq", "fun": lambda th: 2.0 - th[0] - th[3]}]
        res = minimize(f, th0, jac=True, method="SLSQP", bounds=[(0.0, 2.0), (0.0, 2.0), (-1.0, 1.0) if fit_bias else (prior.bias, prior.bias), (-2.0, 2.0)], constraints=cons)
        n_ev = len(np.unique(groups)) if groups is not None else len(y)
        return cls(*(float(v) for v in res.x), tail_cut=prior.tail_cut, n=int(n_ev))


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def log_loss(p, y) -> float:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability(p, y, bins: int = 10) -> list[tuple[float, float, int]]:
    """(mean predicted, observed frequency, count) per probability bin."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum():
            out.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return out


def monotone_decreasing(p) -> np.ndarray:
    """Pool-adjacent-violators: the closest non-increasing sequence (for P(above K) up a ladder)."""
    v = [float(x) for x in p]
    blocks = [[x, 1] for x in v]  # [mean, size]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0] - 1e-12:
            m = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / (blocks[i][1] + blocks[i + 1][1])
            blocks[i] = [m, blocks[i][1] + blocks[i + 1][1]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for m, n in blocks:
        out += [m] * n
    return np.array(out)
