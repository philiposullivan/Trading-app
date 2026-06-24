# Roadmap to 10% per quarter — a portfolio of capacity-constrained shots on goal

Purpose: a full, honest, Python-achievable plan for how this workbook could
realistically target ~10%/quarter (~46%/year). It does not promise the target.
It lays out the only structurally sound way to chase it, the unconventional
avenues worth building, the data and code for each, the decision gates that stop
us fooling ourselves, and the risk controls that keep an account alive.

Read this together with `data/impossibility_argument.txt` and STEPs 16-22 of the
log. Those proved one specific thing: 10%/quarter is NOT reachable from daily US
equity price data, long-only, unlevered. This roadmap respects that result and
goes around it, it does not pretend it away.

---

## 1. The honest reframe — where 10%/quarter can actually come from

The Fundamental Law says achievable return scales with `IC x sqrt(breadth)`,
risk-adjusted, then turned into return by volatility and leverage. We measured
equity-price IC at ~0.035, far below what the target needs. There are exactly
three levers, and only three:

1. Higher IC — information that is NOT in daily price (options surfaces,
   fundamentals, events, alternative data).
2. More breadth — hundreds to thousands of independent bets, which in practice
   means intraday and/or many instruments.
3. Risk premia + leverage — harvest structural premia (carry, volatility) and
   scale a high-Sharpe combined book to the target return, accepting the risk.

The conventional equity path pulls none of these hard enough. The plan pulls all
three, across many small books.

### The insight that makes this realistic: small size is an advantage

A €1,000 to €25,000 account is not competing with Medallion on liquid US
equities, and it should not try. Small size unlocks strategies that are
capacity-constrained, which means they DECAY as money is added, so institutions
literally cannot run them at scale. That is our edge. Crypto funding carry,
volatility-premium selling on single names, micro-cap events, and niche basis
trades all pay best at small size. We hunt where the big players cannot fit.

### Why a portfolio, not a silver bullet

No single retail-accessible book sustainably does 46%/year at acceptable risk.
But uncorrelated books combine. If we field `k` independent books each at
Sharpe ~0.8, the combined Sharpe is ~`0.8 x sqrt(k)`. Five of them gives Sharpe
~1.8. At a 25% annual volatility target that is roughly a 45% expected annual
return before costs, i.e. the neighbourhood of the goal, in good regimes. THIS
is the mechanism. Not one genius signal, a diversified stack of medium ones, then
volatility-targeted and modestly levered. Everything below feeds that engine.

---

## 2. The shot portfolio

Each shot lists the thesis, the Python data path, the method, the honest
edge/risk, and the decision gate it must clear (measured with the existing
`options_ic.py` / bootstrap discipline) before any real capital.

### Tier 1 — structural premia (market-neutral, capacity-constrained, highest priority)

**Shot 1. Crypto funding-rate / basis carry (delta-neutral).**
Thesis: perpetual-futures funding is paid between longs and shorts. When funding
is positive, hold spot and short the perp, earn the funding, hedge out price.
Delta-neutral carry, not a directional bet. Documented retail returns ~8-20% APY,
professional delta-neutral books ~19% in 2025 with sub-1% max drawdown, runnable
from ~$2,000. Capacity-constrained, so it fits small accounts.
Python: `ccxt` (spot + perp on Binance/Bybit/OKX/Hyperliquid), `ccxt.pro` for
websockets. Pull funding history, compute net funding minus fees, rank venues.
Method: screen pairs by trailing funding net of taker fees and borrow, hold the
top market-neutral spreads, roll, exit on funding reversal.
Risk: exchange/counterparty failure, funding flips negative, depeg, liquidation
on the short leg if margin is thin. Forced exits are common, only ~40% of raw
opportunities are positive after costs, so SELECTION and cost modelling are the
whole game.
Gate: paper-track net funding capture for 4-6 weeks. Net annualized carry after
all fees > 10% with max drawdown < 5% on paper -> tiny live.

**Shot 2. Volatility risk premium harvesting (options selling, defined-risk).**
Thesis: implied volatility exceeds realized volatility in most regimes (the
project confirmed VRP > 0 in STEP 18). Systematically sell that premium with
DEFINED-RISK structures (put spreads, iron condors, covered calls,
cash-secured puts), never naked. Documented systematic VRP books compound
~16%/year at Sharpe ~1 with ~15% equity correlation.
Python: `yfinance` / Alpha Vantage / Tradier for chains, `py_vollib` or
`QuantLib` for greeks and pricing, `pandas` for the rules engine. Backtest with
the options-IV history adapters already built (`options_data.py`).
Method: sell 30-45 DTE put spreads / strangles on liquid ETFs and large caps
when IV rank is high, size by a fraction of Kelly, roll or close at 50% profit or
2x loss, hard tail hedge with far OTM longs.
Risk: short-vol tail. Naked sellers have lost -800%. Defined-risk caps this but
caps return too. Vol spikes (2018, 2020) are the kill scenario, so tail hedges
and sizing are mandatory, not optional.
Gate: walk-forward backtest net Sharpe > 0.8 with a bounded worst-month, then
paper, then tiny live.

### Tier 2 — alternative-data cross-sectional alpha (the IC lever)

**Shot 3. Options-implied equity signals (already built).**
Thesis: skew, put-call vol-spread, and VRP predict the cross-section (literature
+ STEP 18). Modules `options_signals.py` / `options_ic.py` / `options_data.py`
are done. Gate: composite IC > 0.035 on the PIT universe with bootstrap CI
excluding zero. Needs an Alpha Vantage key for historical chains.

**Shot 4. Post-earnings-announcement drift (PEAD).**
Thesis: stocks drift in the direction of an earnings surprise for weeks, one of
the most robust documented anomalies, and it is an EVENT signal not a price
signal so it sidesteps the closed equity-price path.
Python: earnings dates + estimates via `yfinance`, Financial Modeling Prep, or
Nasdaq; actuals via EDGAR. Compute standardized unexpected earnings (SUE) and
the earnings-day reaction, rank cross-sectionally.
Method: long top-SUE / positive-reaction names, short bottom, hold 20-60 days,
rebalance around the earnings calendar.
Gate: cross-sectional IC of SUE / drift vs forward return > 0.035, bootstrapped.

**Shot 5. Fundamentals quality + value cross-section (EDGAR XBRL).**
Thesis: value, quality, and earnings-revision factors have cross-sectional power
that monthly price does not. STEP 18 saw ROE/NI changes near the bar on a tiny
bellwether set, untested on the wide universe.
Python: `edgartools` or `sec-api` to pull XBRL financials by FILING date (no
look-ahead), build gross-profitability, accruals, value composites.
Gate: rank-IC on the wide PIT universe > 0.035, bootstrapped.

**Shot 6. Short-horizon event NLP (8-K / earnings-call, 1-3 day windows).**
Thesis: monthly news sentiment was noise (STEP 14b), but news edge lives at the
1-5 day horizon, which monthly aggregation averaged away. Score the language of
8-Ks and earnings calls in tight event windows.
Python: pull filings via EDGAR full-text + `sec-api`, transcripts via FMP, score
with a local FinBERT (`transformers`) or an LLM with a structured schema. Align
to 1-3 day forward returns.
Gate: event-window IC > 0.035, bootstrapped, AND positive net of the wide
bid-ask at that horizon.

**Shot 7. Alt-data sentiment and attention.**
Thesis: retail attention and social sentiment lead short-horizon moves in
smaller names. Capacity-constrained, so again a small-account fit.
Python: `pytrends` (Google Trends), `praw` (Reddit), StockTwits API, Wikipedia
pageview API. Build attention-change and sentiment factors.
Gate: IC > 0.035 with proper PIT alignment (attention as-of date, no future
leakage), bootstrapped. Treat as the lowest-confidence shot.

### Tier 3 — breadth and frequency (the Sharpe-multiplier lever)

**Shot 8. Intraday cross-sectional stat-arb / mean-reversion.**
Thesis: the only mathematically clean way to multiply Sharpe is breadth, and
intraday gives hundreds of near-independent bets per name per year. Short-horizon
reversal on minute bars is a real, well-documented retail-scale effect.
Python: minute/second bars via Alpaca, Polygon.io, or Databento. Backtest with
`vectorbt` or a custom vectorized engine. Residualize each name against its
sector/market, trade the residual reversal.
Risk: costs and slippage dominate at this frequency, so a realistic fill model is
the whole experiment. Most of these die on costs.
Gate: net-of-cost (spread + commission + slippage) Sharpe > 1.0 in walk-forward,
or it is not worth the operational load.

**Shot 9. Crypto intraday momentum / mean-reversion across many pairs.**
Thesis: crypto trades 24/7 across hundreds of pairs with strong intraday
autocorrelation structure, huge breadth, and lighter competition than equities.
Python: `ccxt` / `ccxt.pro` for OHLCV and order books across pairs.
Gate: net-of-fee Sharpe > 1.0 walk-forward, with funding and taker fees modelled.

### Tier 4 — return scaler (apply only to a PROVEN combined book)

**Shot 10. Volatility-targeted modest leverage.**
Thesis: once the combination engine produces a verified Sharpe > 1.2 book, lever
it to a fixed volatility target to lift the return into the goal range. Leverage
does not create Sharpe (STEP 7 proved that), it only scales an existing edge, so
it is applied LAST and only to something already proven.
Python: position sizing in `pandas`, executed via futures / margin / perps.
Risk: leverage scales drawdowns one-for-one and adds financing drag. Hard rule:
leverage capped (e.g. 2x), with a volatility target and an absolute drawdown
kill-switch.

---

## 3. The combination engine (where 10%/quarter is actually produced)

Books that pass their gate are combined, not stacked naively. This is the part
that does the heavy lifting, and it reuses `walkforward_multiasset.py`.

- Estimate each surviving book's covariance from a trailing window only.
- Weight by risk parity or trailing-window min-variance, no ex-post selection.
- Target a fixed portfolio volatility (e.g. 20-25%), which sets the leverage.
- Rebalance monthly or weekly, walk-forward, with costs.

Expected arithmetic, honestly: 4 surviving books at Sharpe ~0.8 and low mutual
correlation combine to Sharpe ~1.5-1.6. At a 25% vol target that is ~38-40%
expected annual return before the leverage and cost drag, which lands near the
target in good regimes and below it in bad ones. The crypto-carry and
vol-premium books are the engine's core because they are the least correlated to
everything else.

---

## 4. Risk management and kill criteria (non-negotiable)

The fastest way to NOT reach the target is to blow up chasing it. These rules
bind every shot.

- Anti-overfitting gate, every book, every time: bootstrap confidence interval on
  the headline metric, sub-period stability (must work in both halves), and seed
  sensitivity. STEP 17 and STEP 22 are the cautionary tale, a +19% book that was
  flat in the first half and swung 8 points of CAGR on the random seed.
- Capital staging: paper -> 1-2% of capital live -> scale only on PROVEN live
  performance that matches the backtest. Never size up on backtest alone.
- Per-book risk budget and a hard per-book drawdown stop that flattens it.
- Tail reserves for the short-vol and crypto-carry books, held in cash, sized for
  the 2018/2020-style spike and the exchange-failure scenario.
- Counterparty diversification in crypto, never all capital on one venue.
- A portfolio-level absolute drawdown kill-switch that halts everything.
- Kelly-fractional sizing (quarter-Kelly or less), never full Kelly.

---

## 5. Python stack and data sources (concrete)

| Need | Library | Source / notes |
|---|---|---|
| Crypto spot/perp, funding, OHLCV | `ccxt`, `ccxt.pro` | Binance/Bybit/OKX/Hyperliquid; funding history + ws |
| Options chains (current) | `yfinance`, `tradier` | free; live only |
| Options chains (historical) | `requests` -> Alpha Vantage `HISTORICAL_OPTIONS`; ThetaData REST | already wired in `options_data.py` |
| Option pricing / greeks | `py_vollib`, `QuantLib`, `mibian` | IV, greeks, structuring |
| Equity intraday bars | `alpaca-py`, Polygon.io, Databento | minute/second; pick by budget |
| Fundamentals (XBRL) | `edgartools`, `sec-api` | by filing date, no look-ahead |
| Earnings dates/estimates | `yfinance`, Financial Modeling Prep, Nasdaq | for PEAD / SUE |
| Filings / transcripts NLP | EDGAR full-text, `sec-api`, FMP, `transformers` (FinBERT) | event-window scoring |
| Social / attention | `pytrends`, `praw`, StockTwits, Wikipedia API | alt-data factors |
| Backtest / vectorized | `vectorbt`, `backtrader`, custom `pandas`/`numpy` | per shot |
| Stats / models | `statsmodels`, `scikit-learn`, `arch` (GARCH) | IC, factors, vol |
| Combine / optimize | `numpy`, `cvxpy`, existing `walkforward_multiasset.py` | risk parity / min-var |
| The honest gate | existing `options_ic.py`, `verify_combo.py` style | bootstrap + sub-period + seed |

Sandbox note: the research sandbox blocks live market endpoints (Yahoo, crypto
exchanges). All live-data shots run on YOUR machine. Backtests on cached/downloaded
data run anywhere. This is why crypto and live options work is a "run locally"
task and the IC/backtest harness work is sandbox-friendly.

---

## 6. Phased execution plan (reviving the workbook)

Phase 0 — foundations (1 week, sandbox-friendly).
Restore `model_registry.py` (last engineering debt). Generalise the IC + bootstrap
harness into one `gate.py` that every shot calls. Build the `ccxt` and EDGAR and
earnings adapters behind the same normalized interface `options_data.py` uses.

Phase 1 — cheap alpha shots, paper only, no capital (2-3 weeks).
Build and IC-gate shots 3 (options-IV, needs the AV key), 4 (PEAD), 5
(fundamentals), 6 (event NLP), 7 (alt-data). Keep only those that clear IC 0.035
with a bootstrap CI excluding zero. Most will fail, that is expected and is the
point. Discard fast.

Phase 2 — structural premia, paper then tiny live (3-4 weeks).
Build shot 1 (crypto carry) and shot 2 (vol premium). Paper-track funding capture
and the put-spread book. These are the most likely to clear, and the most likely
to actually move the return number, because they harvest a premium rather than
predict direction.

Phase 3 — breadth, paper (2-3 weeks).
Build shot 8 (equity intraday) and shot 9 (crypto intraday). These live or die on
the cost model, so build a realistic fill simulator first.

Phase 4 — combine (1-2 weeks).
Feed every surviving book into the combination engine, walk-forward, vol-target,
then add modest leverage (shot 10) only if the combined Sharpe clears 1.2.

Phase 5 — scale on proof.
Move capital up only as live results match backtest. Re-audit quarterly with the
STEP 22 tests. Cut any book whose live IC decays to zero.

---

## 7. Honest probability and expected outcome

This is the part most plans skip. Realistic read:

- Of shots 3-9, expect 2-4 to clear their IC gate. The rest will fail, and that
  is healthy, fast discard is the discipline.
- The two structural-premia books (crypto carry, vol premium) are the most likely
  to be real AND to contribute meaningful return, because they monetise a
  documented premium rather than predict prices. They are also where the tail
  risk concentrates.
- Combined and vol-targeted, a Sharpe ~1.2-1.6 multi-book is a credible outcome.
  With modest leverage that can reach ~10%/quarter IN GOOD REGIMES. It will NOT
  do 10% every quarter, it will have losing quarters, and the short-vol and
  crypto legs carry genuine tail risk that sizing must respect.
- The failure mode to avoid at all costs is reaching for the number with leverage
  on an unproven edge. That hits the target for a while and then gives back
  multiples. Every rule in section 4 exists to prevent exactly that.

Bottom line: 10%/quarter is not impossible the way it was on daily equity prices.
It is reachable as a RISK-MANAGED PORTFOLIO of capacity-constrained premia and
alt-data alpha, sized small, gated hard, and levered only once proven. That is the
honest "how". The next concrete action is Phase 0 plus an Alpha Vantage key to
unlock shot 3, and a read-only exchange API key (e.g. Bybit/Binance) to start
paper-tracking shot 1.
