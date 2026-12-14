"""Volatility forecasts from one-minute log returns.

Two models:
- `blended_sigma`: an EWMA of squared returns (reacts fast) mixed with a longer
  realized variance (stable). Cheap, robust, the default.
- `Garch11T`: GARCH(1,1) with Student-t innovations, fit by maximum likelihood,
  with a proper multi-step variance forecast over the time left to settlement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln


def log_returns(prices: np.ndarray) -> np.ndarray:
    p = np.asarray(prices, dtype=float)
    return np.diff(np.log(p))


def ewma_var(r: np.ndarray, halflife: float) -> float:
    """Exponentially weighted mean of r**2 (zero-mean variance), most recent weighted most."""
    if len(r) == 0:
        return float("nan")
    lam = 0.5 ** (1.0 / halflife)
    w = lam ** np.arange(len(r))[::-1]
    return float(np.sum(w * r**2) / np.sum(w))


def abs_moment(nu: float) -> float:
    """E|Z| for a Student-t with nu degrees of freedom scaled to unit variance (sqrt(2/pi) as nu -> inf)."""
    if nu > 300:
        return float(np.sqrt(2 / np.pi))
    from scipy.special import gamma

    return float(np.sqrt((nu - 2) / nu) * 2 * np.sqrt(nu) * gamma((nu + 1) / 2) / (np.sqrt(np.pi) * (nu - 1) * gamma(nu / 2)))


def ewma_abs(r: np.ndarray, halflife: float) -> float:
    lam = 0.5 ** (1.0 / halflife)
    w = lam ** np.arange(len(r))[::-1]
    return float(np.sum(w * np.abs(r)) / np.sum(w))


def blended_sigma(
    r: np.ndarray,
    halflife: float = 30.0,
    long_window: int = 720,
    mix: float = 0.6,
    floor: float = 1e-5,
    step_nu: float | None = 4.0,
) -> float:
    """Per-step sigma: mix * short (EWMA, halflife) + (1 - mix) * long (last `long_window` steps), in variance.

    With `step_nu` set, each part uses mean |r| / E|Z| instead of mean r**2. One-minute crypto
    returns are so fat-tailed that squared returns make a very noisy estimate; absolute
    returns are far steadier. step_nu=None uses squared returns.
    """
    r = r[np.isfinite(r)]
    if len(r) < 5:
        return floor
    if step_nu:
        c = abs_moment(step_nu)
        short = (ewma_abs(r, halflife) / c) ** 2
        long = (float(np.mean(np.abs(r[-long_window:]))) / c) ** 2
    else:
        short = ewma_var(r, halflife)
        long = float(np.mean(r[-long_window:] ** 2))
    return max(floor, float(np.sqrt(mix * short + (1 - mix) * long)))


def _garch_path(x: np.ndarray, om: float, a: float, b: float, h0: float) -> np.ndarray:
    """h[0] = h0, h[t] = om + a * x[t-1]**2 + b * h[t-1], as a linear filter (fast)."""
    u = om + a * x[:-1] ** 2
    rest = lfilter([1.0], [1.0, -b], u, zi=np.array([b * h0]))[0]
    return np.concatenate([[h0], rest])


def _t_loglik(z: np.ndarray, nu: float) -> np.ndarray:
    """Log density of a Student-t scaled to unit variance."""
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    return c - (nu + 1) / 2 * np.log1p(z**2 / (nu - 2))


@dataclass
class Garch11T:
    omega: float = 0.0
    alpha: float = 0.05
    beta: float = 0.9
    nu: float = 6.0
    last_var: float = 0.0  # conditional variance for the NEXT step
    scale: float = 1e4  # returns are fit in basis points for conditioning

    @classmethod
    def fit(cls, r: np.ndarray) -> "Garch11T":
        r = np.asarray(r, float)
        r = r[np.isfinite(r)]
        x = (r - r.mean()) * 1e4
        var0 = float(np.var(x)) or 1.0

        def nll(theta: np.ndarray) -> float:
            om, a, b, nu = theta
            if om <= 0 or a < 0 or b < 0 or a + b >= 0.999 or nu <= 2.05:
                return 1e12
            h = _garch_path(x, om, a, b, var0)
            z = x / np.sqrt(h)
            return float(-np.sum(_t_loglik(z, nu) - 0.5 * np.log(h)))

        best = None
        for a0, b0 in [(0.05, 0.90), (0.10, 0.85), (0.03, 0.95)]:
            om0 = var0 * (1 - a0 - b0)
            res = minimize(nll, np.array([om0, a0, b0, 6.0]), method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6})
            if best is None or res.fun < best.fun:
                best = res
        om, a, b, nu = best.x
        h = _garch_path(x, om, a, b, var0)[-1]
        nxt = om + a * x[-1] ** 2 + b * h
        return cls(omega=om, alpha=a, beta=b, nu=nu, last_var=nxt)

    def refilter(self, r: np.ndarray) -> "Garch11T":
        """Same parameters, conditional variance re-run over new returns (cheap; no refit)."""
        r = np.asarray(r, float)
        r = r[np.isfinite(r)]
        x = (r - r.mean()) * self.scale
        h = _garch_path(x, self.omega, self.alpha, self.beta, float(np.var(x)) or 1.0)[-1]
        nxt = self.omega + self.alpha * x[-1] ** 2 + self.beta * h
        return Garch11T(self.omega, self.alpha, self.beta, self.nu, nxt, self.scale)

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def long_run_var(self) -> float:
        return self.omega / max(1e-12, 1 - self.persistence)

    def total_var(self, steps: float) -> float:
        """Variance of the summed return over the next `steps` steps (in raw return units)."""
        k = int(np.ceil(max(steps, 0)))
        if k == 0:
            return 0.0
        p = self.persistence
        vl = self.long_run_var
        path = vl + p ** np.arange(k) * (self.last_var - vl)
        frac = steps - (k - 1)  # partial last step
        tot = float(np.sum(path[:-1]) + frac * path[-1])
        return tot / self.scale**2

    def sigma_per_step(self, steps: float) -> float:
        """Average per-step sigma over the horizon, comparable to `blended_sigma`."""
        return float(np.sqrt(self.total_var(steps) / max(steps, 1e-9)))


def fit_t_df(r: np.ndarray, lo: float = 2.5, hi: float = 60.0) -> float:
    """Tail thickness of standardized returns (Student-t degrees of freedom), by MLE."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if len(r) < 50:
        return 5.0
    z = (r - r.mean()) / r.std()
    grid = np.linspace(lo, hi, 300)
    ll = [np.sum(_t_loglik(z, nu)) for nu in grid]
    return float(grid[int(np.argmax(ll))])


def horizon_df(r: np.ndarray, k: int = 15, lo: float = 3.0, hi: float = 60.0) -> float:
    """Tail thickness of k-step returns (what a contract settling k steps out actually faces).

    Fat-tailed one-step returns get closer to normal when summed, unless volatility
    clusters or jumps; fitting on overlapping k-step sums captures both effects.
    """
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if len(r) < 4 * k:
        return 8.0
    s = np.convolve(r, np.ones(k), mode="valid")
    return fit_t_df(s, lo, hi)
