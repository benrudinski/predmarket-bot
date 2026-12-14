import numpy as np
import pytest

from pmbot.models.calibration import Pool, log_loss, monotone_decreasing, reliability
from pmbot.models.pricing import effective_steps, prob_above, prob_settle
from pmbot.models.vol import Garch11T, abs_moment, blended_sigma, fit_t_df, horizon_df


def test_prob_above_basics():
    p = prob_above(100.0, np.array([90, 100, 110]), 0.01, 100)
    assert p[0] > 0.8 and abs(p[1] - 0.5) < 0.02 and p[2] < 0.2
    assert np.all(np.diff(p) < 0)


def test_prob_above_normal_limit():
    from scipy.stats import norm

    s, k, sig, n = 100.0, 103.0, 0.002, 400
    exact = 1 - norm.cdf(np.log(k / s) / (sig * np.sqrt(n)))
    assert prob_above(s, np.array([k]), sig, n, df=1000)[0] == pytest.approx(exact, abs=2e-3)


def test_fat_tails_move_mass_outward():
    k = np.array([100 * np.exp(0.06)])  # 3 sigma out
    assert prob_above(100.0, k, 0.002, 400, df=3)[0] < prob_above(100.0, k, 0.002, 400, df=1000)[0] * 1.5
    far = np.array([100 * np.exp(0.12)])  # 6 sigma out: t has far more mass
    assert prob_above(100.0, far, 0.002, 400, df=3)[0] > prob_above(100.0, far, 0.002, 400, df=1000)[0]


def test_effective_steps_accounts_for_average():
    assert effective_steps(60, 1) == pytest.approx(60 - 2 / 3)
    assert effective_steps(0.2, 1) > 0


def test_prob_settle_between():
    p = prob_settle("between", 95, 105, 100.0, 0.01, 50)
    assert 0 < p < 1
    assert p == pytest.approx(prob_above(100.0, np.array([95.0]), 0.01, 50)[0] - prob_above(100.0, np.array([105.0]), 0.01, 50)[0])


def test_blended_sigma_recovers_truth():
    rng = np.random.default_rng(0)
    r = 0.001 * rng.standard_normal(5000)
    assert blended_sigma(r, step_nu=None) == pytest.approx(0.001, rel=0.1)
    assert blended_sigma(r, step_nu=1000) == pytest.approx(0.001, rel=0.1)


def test_abs_moment():
    assert abs_moment(1e6) == pytest.approx(np.sqrt(2 / np.pi))
    rng = np.random.default_rng(1)
    z = rng.standard_t(5, 400000) * np.sqrt(3 / 5)
    assert abs_moment(5) == pytest.approx(np.mean(np.abs(z)), rel=0.01)


def test_fit_t_df():
    rng = np.random.default_rng(2)
    assert fit_t_df(rng.standard_t(4, 20000)) < 7
    assert fit_t_df(rng.standard_normal(20000)) > 15
    assert horizon_df(rng.standard_normal(5000)) > 10


def test_garch_recovers_parameters():
    rng = np.random.default_rng(3)
    om, a, b = 0.05, 0.1, 0.85
    h, x = om / (1 - a - b), []
    for _ in range(6000):
        e = np.sqrt(h) * rng.standard_normal()
        x.append(e)
        h = om + a * e * e + b * h
    g = Garch11T.fit(np.array(x) * 1e-4)
    assert g.persistence == pytest.approx(a + b, abs=0.05)
    assert 0.05 < g.alpha < 0.18
    assert g.sigma_per_step(30) > 0


def test_pava_monotone():
    p = np.array([0.9, 0.8, 0.85, 0.5, 0.55, 0.1])
    q = monotone_decreasing(p)
    assert np.all(np.diff(q) <= 1e-12)
    assert q.sum() == pytest.approx(p.sum())


def test_pool_learns_market_bias():
    rng = np.random.default_rng(4)
    true = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(size=true.size) < true).astype(float)
    lo = np.log(true / (1 - true))
    mkt = 1 / (1 + np.exp(-(0.6 * lo + 0.5 * rng.standard_normal(true.size))))  # longshot-biased, noisy market
    model = 1 / (1 + np.exp(-(lo + 0.5 * rng.standard_normal(true.size))))  # equally noisy, unbiased model
    pool = Pool.fit(model, mkt, y, l2=1.0)
    assert log_loss(pool(model, mkt), y) < min(log_loss(mkt, y), log_loss(model, y))
    assert pool.w_model > 0.3 and pool.w_market > 0.3  # independent noise: both carry information


def test_pool_grouped_counts_events():
    rng = np.random.default_rng(5)
    p = rng.uniform(0.1, 0.9, 1000)
    y = (rng.uniform(size=1000) < p).astype(float)
    pool = Pool.fit(p, p, y, groups=np.repeat(np.arange(50), 20))
    assert pool.n == 50


def test_reliability_bins():
    p = np.linspace(0.01, 0.99, 1000)
    y = (np.random.default_rng(6).uniform(size=1000) < p).astype(float)
    rows = reliability(p, y, 10)
    assert len(rows) == 10
    assert all(abs(a - b) < 0.2 for a, b, _ in rows)
