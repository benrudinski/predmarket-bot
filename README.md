# pmbot

A trading bot for Kalshi's hourly crypto markets ("Bitcoin above $X at 5pm?").
It prices every strike in the ladder from a volatility model, blends that with
the market's own price using weights it learns from settled events, sizes the
whole ladder at once with Kelly, and trades it under hard risk limits. It comes
with a backtester that replays real settled markets minute by minute.

**Paper trading is the default.** Live trading exists but is experimental,
untested with real money, and locked behind two separate opt-ins.

```
pmbot scan                     # price the next event right now (read-only)
pmbot backtest --days 3        # replay the last 3 days of settled markets
pmbot backtest --synthetic     # replay fake markets where the truth is known
pmbot paper                    # paper trade against live order books

# carry what the backtest learned (blend weights, tails, basis) into trading:
pmbot backtest --days 14 --save-calib calib.json
pmbot paper --calib calib.json
```

## How it works

Each KXBTCD event is a ladder of ~180 contracts, one per strike, that all settle
on the same number: the 60-second average of the CF Benchmarks BTC index at the
close. A YES on strike K pays $1 if that number is above K.

**1. Volatility.** From Coinbase minute candles (`models/vol.py`):

- *blend* (default): an EWMA of recent returns mixed with a 12-hour window.
  Minute crypto returns are very fat-tailed, so it estimates scale from mean
  absolute returns (scaled by the Student-t E|Z|) instead of squared returns,
  which a single jump can wreck.
- *garch*: GARCH(1,1) with Student-t innovations, fit by maximum likelihood,
  forecasting the average variance over the time left.

**2. Probability.** P(settle > K) from a scaled Student-t on log price
(`models/pricing.py`):

- The tail thickness is fit on overlapping 15-minute returns, the horizon the
  bot actually trades at, rather than on 1-minute returns.
- The horizon is shortened by 2/3 of the averaging window, because averaging
  removes variance.
- A basis term corrects for the gap between Coinbase and the settlement index,
  estimated from past settlements.

**3. Calibration.** The model's probability and the market's mid are pooled in
log-odds (`models/calibration.py`):

```
p = sigmoid(a * logit(p_model) + b * logit(p_market) + c)
```

- `a`, `b` and `c` are refit walk-forward on settled events only.
- Each event counts once, however many quotes it produced, because the strikes
  of one event share a single outcome.
- The fit is shrunk toward a prior that trusts the market (a = 0.25, b = 0.75),
  so the model has to earn its weight.
- The ladder is then forced to be monotone in strike with pool-adjacent-violators.

**4. Sizing.** All strikes in an event pay off on the same number, so sizing each
one with its own Kelly bet would badly overbet (`strategy/kelly.py`).

- The bot sets up the joint problem over outcome states (which gap between
  strikes the price lands in).
- It maximizes expected log wealth over all legs at once (SLSQP, with Kalshi's
  fee in the cost).
- It then bets a fraction (default 1/4) of that optimum.
- A leg is only considered if it clears 4¢ of expected profit per contract
  after fees.

**Learning while it trades.** `learn.py` holds the walk-forward refit used by
both the backtester and the engine:

- In paper or live mode, every priced quote is remembered.
- When Kalshi publishes an hour's result, those quotes are labelled.
- Every 12 settled hours, the tails and the blend are refit on recent hours only.
- The state survives restarts.

**5. Risk.** `risk.py` enforces:

- Maximum spend per event: 5% of equity.
- Maximum open exposure: 25% of equity.
- A daily loss stop at 5%.
- A drawdown kill switch at 20%.
- No trading in the last 3 minutes before close.
- No trading on a stale spot price.

**6. Execution.** `execution/paper.py` walks the live order book level by level
and charges the real taker fee, `ceil(0.07 · C · P · (1−P))`.
`execution/kalshi_live.py` signs requests with RSA-PSS and only sends
immediate-or-cancel limit orders.

## Backtest

`pmbot backtest` downloads every settled event in the window (`backtest/dataset.py`):

- Minute bid/ask candles for the strikes near the money.
- Coinbase minute candles, including 12 hours of lookback.

Everything is cached under `.cache/`. The replay (`backtest/runner.py`) then
steps through each event's last 55 minutes every 5 minutes and runs exactly
the code the live engine runs.

To keep the replay honest:

- **No lookahead.** Volatility uses only spot data up to the decision minute,
  and the calibration pool is only refit on events that had already settled.
- **Latency.** An order goes in at the ask the bot saw, and only fills if the
  next minute's ask is still at or below it, so a price that moves away is a
  missed trade, not a free one.
- **Depth.** Historical order-book depth isn't available, so fills are capped
  at 250 contracts per leg per decision.
- **Fees** are charged on every fill.

Uncertainty is reported honestly by resampling whole hours, since an hour's
strikes and trades share a single outcome:

- A 90% interval for P&L.
- An interval for how much more (or less) accurate the bot is than the market.

It writes an HTML report with the equity curve, calibration (reliability)
chart, statistics and trade list.

### Synthetic check

`backtest/sim.py` builds markets where the true probability is known. Spot is a
random walk whose volatility changes every hour. The "market" quotes the truth
with a longshot bias (a slope on log-odds) plus noise.

The tests (`tests/test_backtest.py`) require two things over several random seeds:

- **Biased markets:** the bot makes money, and its pooled probability beats the
  market it trades against.
- **Efficient markets:** the bot mostly stays out and loses little, since there
  is nothing to find.

Mean return over 8 seeds of 120 events:

| market | mean return | contracts traded |
|---|---|---|
| biased (slope 0.7) | +9.1% | ~2,000 |
| efficient (slope 1.0) | +0.6% | ~290 |

### Real data

All on KXBTCD, with a $1,000 starting bankroll.

| | first version, Dec 4–14 | fixed, Dec 4–14 | **fixed, unseen Nov 20–Dec 4** |
|---|---|---|---|
| hourly events | 237 | 237 | 329 |
| fills / contracts | 119 / 2,940 | 1 / 6 | 20 / 88 |
| P&L | −$179 (−17.9%) | +$1.47 (+0.15%) | **+$9.55 (+0.95%)** |
| max drawdown | 21.8% (kill switch fired) | 0.0% | 0.3% |
| out-of-sample log loss, market | 0.2658 | 0.2658 | 0.2027 |
| out-of-sample log loss, bot | 0.2677 | 0.2667 | 0.2030 |
| P&L, 90% interval (hours resampled) | −$401 to +$57 | $0 to +$4 | −$3 to +$24 |
| bot more accurate than market in | 24% of resamples | 15% | 28% |

Reports: `reports/kxbtcd_10d.html`, `reports/kxbtcd_10d_fixed.html`, `reports/kxbtcd_holdout.html`.

**What went wrong in the first version.** Every 12 hours the bot refits how it
blends its own probability with the market's. That fit included a bias term,
and in early December it quickly learned "YES settles less often than priced",
i.e. that bitcoin would keep falling.

- Consecutive hours share a trend, so a few days of one direction looked like
  hundreds of independent data points.
- The bot then made 14 large, correlated bets on that trend and lost 18%.
- Turning the bias back on reproduces the loss exactly.
- I first blamed the tails; that was wrong. The losses were 14 correlated bets,
  not a shape problem (t = −1.3 across hours).

**The fix**, designed on Dec 4–14 only:

- The pool holds the bias at 0. Which way bitcoin drifts over an hour isn't
  forecastable; `fit_bias = true` brings it back.
- Tails are fit to how contracts actually settled (`models/tails.py`).
- The pool has a separate model weight for contracts priced under ~12¢ or over ~88¢.
- At most 2% of equity per hour, and only contracts priced 10–90¢.

**The test.** The fixed version was then run once on Nov 20–Dec 4, data it had
never been tuned on.

- It made 20 small trades and finished up 0.95%, with a 0.3% max drawdown.
- Its out-of-sample log loss was still a hair worse than the market's (0.2030 vs 0.2027),
  and when whole hours are resampled it came out more accurate in only 28% of draws.
- So the gain is luck, not edge. The honest summary is that it stopped losing,
  not that it found an edge.
- The hourly bitcoin ladder looks efficient to this model.

Ideas not yet tested: other series (`KXETHD`, the daily 5pm event), and
features the market might underweight (order flow, funding rates, implied vol
from options).

## Live trading

Don't, unless you've paper traded for a while and read `execution/kalshi_live.py`.
It has not been tested against a funded account. To turn it on you need all of:

```
pip install -e ".[live]"
export KALSHI_KEY_ID=...            # from your Kalshi account settings
export KALSHI_KEY_PATH=key.pem      # never commit this
export PMBOT_LIVE=I_UNDERSTAND_THIS_USES_REAL_MONEY
pmbot live --i-accept-real-money-risk
```

## Setup

```
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
pytest
```

Settings live in dataclasses in `src/pmbot/config.py`. Override any of them with
a TOML file (`pmbot -c config.toml ...`); see `config.example.toml`.

```
src/pmbot/
  data/        kalshi.py (markets, books, candles)   spot.py (Coinbase)
  models/      vol.py   pricing.py   calibration.py
  strategy/    fees.py  kelly.py     signal.py (shared by backtest and live)
  execution/   paper.py kalshi_live.py
  backtest/    dataset.py runner.py  sim.py  report.py
  risk.py  engine.py  config.py  cli.py
```

Not investment advice. Prediction markets can and do take your money.
