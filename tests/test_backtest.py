"""End-to-end on synthetic markets where the truth is known."""

import numpy as np

from pmbot.backtest.report import write_report
from pmbot.backtest.runner import run
from pmbot.backtest.sim import synthetic_events
from pmbot.config import Config


def _runs(slope, noise, seeds=range(10, 16)):
    return [run(synthetic_events(120, seed=sd, slope=slope, noise=noise), Config()) for sd in seeds]


def test_profits_when_market_is_biased(tmp_path):
    res = _runs(0.7, 0.1)
    assert np.mean([r.stats["return"] for r in res]) > 0.02
    assert np.mean([r.stats["logloss_p_final"] - r.stats["logloss_p_mkt"] for r in res]) < 0  # pool beats the market it trades
    assert write_report(res[0], tmp_path / "r.html").stat().st_size > 1000


def test_mostly_stays_out_when_market_is_efficient():
    eff = _runs(1.0, 0.02)
    biased = _runs(0.7, 0.1)
    assert max(r.stats["max_drawdown"] for r in eff) < 0.2  # risk limits keep losses bounded
    assert np.mean([r.stats["contracts"] for r in eff]) < 0.5 * np.mean([r.stats["contracts"] for r in biased])
    assert abs(np.mean([r.stats["return"] for r in eff])) < 0.08


def test_no_lookahead_in_calibration():
    ev = synthetic_events(60, seed=13)
    res = run(ev, Config())
    oos = np.array(res.samples["oos"])
    # the pool is only used after enough events have settled
    first_oos = int(np.argmax(oos)) if oos.any() else len(oos)
    assert first_oos > 0
