import json
import numpy as np
import pytest

from pmbot.config import Config, RiskConfig, load_config
from pmbot.execution.kalshi_live import KalshiLive, LiveDisabled
from pmbot.execution.paper import PaperBroker
from pmbot.risk import RiskManager
from pmbot.strategy.fees import taker_fee
from pmbot.strategy.kelly import Leg, candidate_legs, kelly_binary, ladder_kelly


def test_taker_fee_rounds_up_to_cent():
    assert taker_fee(0.5, 1) == 0.02  # 0.0175 -> 0.02
    assert taker_fee(0.5, 100) == 1.75
    assert taker_fee(0.01, 1) == 0.01
    assert taker_fee(0.5, 0) == 0.0


def test_kelly_binary():
    assert kelly_binary(0.6, 0.5) == pytest.approx(0.2)
    assert kelly_binary(0.4, 0.5) == 0.0


def test_candidate_legs_need_edge_after_fees():
    p = np.array([0.70, 0.50, 0.20])
    yes_ask = np.array([0.60, 0.51, 0.25])
    no_ask = np.array([0.42, 0.51, 0.70])
    legs = candidate_legs(p, yes_ask, no_ask, 0.07, 0.04)
    assert [(l.index, l.side) for l in legs] == [(0, "yes"), (2, "no")]


def test_ladder_kelly_respects_budget_and_correlation():
    p = np.array([0.9, 0.7, 0.5, 0.3, 0.1])
    yes_ask = np.array([0.85, 0.62, 0.42, 0.22, 0.05])
    legs = candidate_legs(p, yes_ask, 1 - yes_ask + 0.01, 0.07, 0.02)
    sized = ladder_kelly(p, legs, bankroll=1000, budget=50, kelly_frac=1.0)
    cost = sum(l.count * l.price for l in sized)
    assert 0 < cost <= 50 * 1.05
    # sizing each leg independently would bet much more than the joint optimum
    solo = sum(kelly_binary(p[l.index], l.price) for l in legs) * 1000
    assert cost < solo


def test_ladder_kelly_no_edge_no_bet():
    p = np.array([0.6, 0.4])
    legs = [Leg(0, "yes", 0.6, 0.0)]
    assert ladder_kelly(p, legs, 1000, 100, 1.0) == []


def test_paper_broker_walks_book_and_settles():
    b = PaperBroker(cash=100.0)
    fills = b.buy(0, "T1", "E", "yes", 30, 0.55, [(0.50, 10), (0.55, 10), (0.60, 50)])
    assert sum(f.count for f in fills) == 20  # stops at the limit
    spent = 100.0 - b.cash
    assert spent == pytest.approx(10 * 0.50 + 10 * 0.55 + sum(f.fee for f in fills))
    assert b.event_cost("E") == pytest.approx(spent)
    pnl = b.settle("T1", "yes")
    assert pnl == pytest.approx(20 - spent)
    assert b.cash == pytest.approx(100 - spent + 20)
    assert not b.positions


def test_paper_broker_cash_limit(tmp_path):
    b = PaperBroker(cash=5.0)
    b.buy(0, "T", "E", "no", 100, 0.5, [(0.5, 100)])
    assert b.cash >= 0
    b.save(tmp_path / "s.json")
    b2 = PaperBroker.load(tmp_path / "s.json")
    assert b2.cash == b.cash and b2.open_cost() == pytest.approx(b.open_cost())


def test_risk_limits_and_halts():
    r = RiskManager(RiskConfig(max_event_frac=0.05, max_total_frac=0.2, daily_loss_frac=0.05, max_drawdown_frac=0.1))
    r.update(1000, 0)
    assert r.budget(1000, 0, 0) == pytest.approx(50)
    assert r.budget(1000, 40, 0) == pytest.approx(10)
    assert r.budget(1000, 0, 195) == pytest.approx(5)
    r.update(940, 100)
    assert r.halted.startswith("daily") and r.budget(940, 0, 0) == 0
    r.update(945, 86400 + 5)  # new day clears a daily halt
    assert not r.halted
    r.update(890, 86400 + 10)
    assert r.halted.startswith("drawdown")
    assert not r.tradable_time(60) and r.tradable_time(1200)


def test_live_is_off_without_opt_in(monkeypatch, tmp_path):
    monkeypatch.delenv("PMBOT_LIVE", raising=False)
    with pytest.raises(LiveDisabled):
        KalshiLive("id", tmp_path / "missing.pem")


def test_config_overrides(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text('[strategy]\nkelly_frac = 0.1\nseries = ["KXETHD"]\n[risk]\nmax_event_frac = 0.02\n')
    c = load_config(f)
    assert c.strategy.kelly_frac == 0.1 and c.strategy.series == ["KXETHD"] and c.risk.max_event_frac == 0.02
    f.write_text("[strategy]\nnope = 1\n")
    with pytest.raises(KeyError):
        load_config(f)


def test_calibration_round_trip():
    from pmbot.models.calibration import Pool
    from pmbot.models.tails import TailFit
    from pmbot.strategy.signal import Pricer

    a = Pricer(Config().model)
    a.pool = Pool(0.3, 0.7, 0.0, -0.2, 2.0, n=50)
    a.tails = TailFit(5.0, 0.9, n=50)
    a.basis = 1e-4
    b = Pricer(Config().model)
    b.load_calibration(json.loads(json.dumps(a.calibration())))
    assert b.pool == a.pool and b.tails == a.tails and b.basis == a.basis


def test_online_learner_labels_refits_and_persists(tmp_path):
    from types import SimpleNamespace

    from pmbot.learn import OnlineLearner
    from pmbot.strategy.signal import Ladder, Pricer

    cfg = Config().model
    cfg.calib_min_events = 5
    rng = np.random.default_rng(3)
    learner = OnlineLearner(cfg, refit_every=3, path=tmp_path / "l.json")
    pricer = Pricer(cfg)
    results = {}
    for e in range(8):
        strikes = np.array([99.0, 100.0, 101.0])
        lad = Ladder([f"E{e}-{k}" for k in range(3)], strikes, np.array([0.7, 0.45, 0.2]), np.array([0.72, 0.47, 0.22]))
        dec = SimpleNamespace(ladder=lad, x=np.log(strikes / 100), s=0.01, p_model=np.array([0.8, 0.5, 0.2]))
        learner.record(f"E{e}", close_ts=e * 3600.0, dec=dec)
        settle = 100 + rng.normal()
        results[f"E{e}"] = {t: ("yes" if settle > k else "no") for t, k in zip(lad.tickers, strikes)}
    assert learner.resolve(now=3600.0 * 2.5, results_for=lambda ev: results[ev]) == 3  # only finished hours
    assert not learner.maybe_refit([pricer])  # 3 < calib_min_events
    assert learner.resolve(now=1e9, results_for=lambda ev: results[ev]) == 5
    assert learner.maybe_refit([pricer]) and pricer.pool.n == 8 and pricer.tails is not None
    learner.save()
    again = OnlineLearner(cfg, refit_every=3, path=tmp_path / "l.json")
    assert again.hist.n_events == 8 and not again.pending


def test_maker_legs_improve_or_join_the_bid():
    from pmbot.strategy.kelly import maker_legs

    p = np.array([0.60, 0.20, 0.50])
    bid = np.array([0.50, 0.30, 0.49])
    ask = np.array([0.55, 0.34, 0.50])
    legs = {(l.index, l.side): l for l in maker_legs(p, bid, ask, 0.0175, 0.02)}
    assert legs[(0, "yes")].price == 0.51 and legs[(0, "yes")].improved  # wide spread: a cent above the bid
    assert legs[(1, "no")].price == 0.67 and legs[(1, "no")].improved  # NO bid = 1 - YES ask = 0.66
    assert (2, "yes") not in legs and (2, "no") not in legs  # 1c spread, no edge at the bid
    assert all(l.maker and l.price < (ask[l.index] if l.side == "yes" else 1 - bid[l.index]) for l in legs.values())


def test_maker_bid_fills_only_when_the_ask_comes_down():
    from types import SimpleNamespace

    from pmbot.backtest.runner import _maker_fill
    from pmbot.strategy.kelly import Leg

    grid = np.arange(1, 11) * 60.0
    ev = SimpleNamespace(quote_ts=grid, close_ts=grid[-1] + 600,
                         asks=np.array([[0.55, 0.55, 0.53, 0.51, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50]]),
                         bids=np.array([[0.50, 0.50, 0.50, 0.49, 0.48, 0.48, 0.48, 0.48, 0.48, 0.48]]))
    first = Leg(0, "yes", 0.51, 0.05, 10, maker=True, improved=True)
    assert _maker_fill(ev, 0, 0, first, 5, 180) == (0.51, grid[3])  # touched at minute 3
    joined = Leg(0, "yes", 0.51, 0.05, 10, maker=True, improved=False)
    assert _maker_fill(ev, 0, 0, joined, 5, 180) == (0.51, grid[4])  # behind the queue: needs 0.50
    assert _maker_fill(ev, 0, 0, Leg(0, "yes", 0.45, 0.05, 10, maker=True, improved=True), 5, 180) is None
    no = Leg(0, "no", 0.45, 0.05, 10, maker=True, improved=True)  # NO ask = 1 - YES bid, never below 0.50
    assert _maker_fill(ev, 0, 0, no, 5, 180) is None


def test_edge_gate_opens_only_on_a_record():
    from pmbot.learn import EdgeGate, hour_logloss_diff

    rng = np.random.default_rng(0)
    g = EdgeGate(min_events=10, window=50, confidence=0.75)
    for _ in range(9):
        g.add(-0.01)
    assert not g.open()  # too few hours, however good
    g.add(-0.01)
    assert g.open()
    noise = EdgeGate(min_events=10, window=50, confidence=0.75)
    for _ in range(50):
        noise.add(float(rng.normal(0.002, 0.01)))
    assert not noise.open()  # slightly worse than the market on average
    y = np.array([1.0, 0.0])
    assert hour_logloss_diff([0.9, 0.1], [0.6, 0.4], y) < 0 < hour_logloss_diff([0.6, 0.4], [0.9, 0.1], y)


def test_learner_scores_out_of_sample_hours_for_the_gate(tmp_path):
    from types import SimpleNamespace

    from pmbot.learn import OnlineLearner
    from pmbot.strategy.signal import Ladder

    learner = OnlineLearner(Config().model, refit_every=3, path=tmp_path / "l.json")
    lad = Ladder(["A", "B"], np.array([99.0, 101.0]), np.array([0.6, 0.3]), np.array([0.62, 0.32]))
    dec = SimpleNamespace(ladder=lad, x=np.array([-0.01, 0.01]), s=0.01, p_model=np.array([0.9, 0.1]), p_final=np.array([0.8, 0.2]))
    learner.record("E1", 0.0, dec, oos=False)  # pool not fit yet: learns from it, doesn't score it
    learner.record("E2", 3600.0, dec, oos=True)
    learner.resolve(1e9, lambda ev: {"A": "yes", "B": "no"})
    assert learner.hist.n_events == 2 and len(learner.gate.diffs) == 1 and learner.gate.diffs[0] < 0
    learner.save()
    assert OnlineLearner(Config().model, 3, tmp_path / "l.json").gate.diffs == learner.gate.diffs


def test_live_refuses_maker_mode():
    from pmbot.engine import Engine

    cfg = Config()
    cfg.strategy.mode = "maker"
    with pytest.raises(ValueError):
        Engine(cfg, broker=object())
