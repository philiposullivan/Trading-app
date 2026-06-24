# Options-implied alpha — design, sourcing, and build plan

Status: design + working scaffolding (STEP 18). Code shipped this session:
`options_signals.py`, `options_ic.py`, `options_data.py`. All three pass an
offline self-test. No historical options data is purchased yet, so no real IC
number exists. This document explains what to build, where to get the data in
Python, how the strategy is constructed, and what it can and cannot realistically
do for the 10%/quarter target.

## 1. Why options data, specifically

The impossibility argument (see `data/impossibility_argument.txt`) showed the
ceiling is a property of the INPUTS, not the model. Daily price and volume are
the most arbitraged inputs in markets, so their cross-sectional information
coefficient tops out around 0.06 to 0.08, and the project's honest point-in-time
figure is +0.035. To move that number you need information the price series does
not contain.

Option prices carry exactly that kind of information. An option price is a bet on
the FULL distribution of future returns, not just the mean. Decomposed, it gives
the market's forward-looking estimate of volatility, of asymmetry (skew), and of
tail risk, plus a record of where informed, leverage-seeking traders are
positioning. None of that is recoverable from the underlying's daily closes.
Three facts make it a genuine, separate source of edge.

First, implied volatility is forward-looking where realized volatility is
backward-looking. The gap between them (the variance risk premium) is itself
priced and predicts returns. Second, the shape of the volatility surface (the
put-versus-call smirk) encodes the market's fear of downside in a single name,
and a steeper smirk has historically preceded lower returns. Third, deviations
from put-call parity reveal where informed flow is, because option markets are
where leverage and directional conviction concentrate.

## 2. The signals (all in `options_signals.py`)

Each signal is computable from one end-of-day chain snapshot plus a short
trailing history. The documented cross-sectional predictive sign and the rough
effect size from the literature are listed so expectations stay grounded. Real
single-name option IC in published work runs roughly 0.03 to 0.06 per signal,
comparable to or modestly above the project's +0.035 bar, not an order of
magnitude above it.

`iv_skew` (Xing, Zhang, Zhao 2010). IV of the out-of-the-money put minus IV of
the at-the-money call, near 30 days to expiry. A steeper smirk predicts LOWER
forward returns, so the predictive sign is negative.

`vol_spread` (Cremers, Weinbaum 2010). Open-interest-weighted IV of calls minus
IV of puts at matched strikes, the deviation from put-call parity. When calls are
richer than puts the sign is positive (higher forward returns).

`term_slope`. At-the-money IV at roughly 90 days minus at roughly 30 days. A
negative slope (backwardation) flags near-term stress and is used as a risk and
timing feature rather than a standalone alpha.

`iv_rank`. Percentile of today's 30-day at-the-money IV inside its own trailing
252-day range. A vol-regime and mean-reversion feature.

`vrp`. Variance risk premium proxy, the 30-day at-the-money IV minus trailing
realized volatility. The realized-implied spread predicts the cross-section
(Bali and others).

`pc_ratio`. Put open interest divided by call open interest, a sentiment and flow
candidate with a mixed sign in the literature, included so it can be tested
rather than assumed.

The module also defines `SIGNAL_SIGN`, which orients each raw signal so a
sign-aware equal-weight composite can be formed. The composite is the thing most
likely to clear the bar, because the individual signals are partly independent
(skew, term structure, and flow are different facets of the surface).

## 3. Where to source the data in Python

The single hard constraint is HISTORY. Current chains are free everywhere, but a
real backtest needs the full surface as it stood on each past date, with greeks
and IV. That is the product you pay for. The tiers below are all reachable from
Python and are wired as adapters in `options_data.py` behind one normalized
schema, so the strategy code never changes when you upgrade the source.

| Tier | Source | Cost (2026) | History | Python access | Best for |
|---|---|---|---|---|---|
| 0 | yfinance | free | none (today only) | `yfinance` package | wiring + live paper trade |
| 1 | Alpha Vantage | ~$50/mo (free 25/day) | 15+ yrs, per-date chain w/ greeks+IV | `HISTORICAL_OPTIONS` REST | cheapest real backtest, pilot |
| 2 | ThetaData | ~$40-160/mo | deep, bulk EOD greeks | local Theta Terminal REST (127.0.0.1:25510) | fast full-universe backtest |
| 3 | ORATS / Polygon.io | ~$200+/mo | deep, pre-computed surfaces / tick | REST + SDKs | production, 98 indicators / tick |
| 4 | OptionMetrics IvyDB | institutional | the research standard, 1996+ | site license / flat files | academic-grade validation |

The recommended path is Tier 0 to wire and paper-trade the live signal today for
zero cost, then Tier 1 (Alpha Vantage) to run the first real IC pilot on roughly
30 to 50 liquid names because it returns a full historical chain for any past
date in one HTTP call and the free key already allows a small pilot. If and only
if the pilot IC clears the +0.035 bar with a bootstrap confidence interval that
excludes zero, upgrade to Tier 2 (ThetaData) for a fast full-universe backtest.
The adapters for all three are already written.

`options_data.py` normalizes every source to one schema
(`expiry, dte, right, strike, iv, bid, ask, volume, open_interest`) plus a spot
price, caches each pull to `data/options/<source>/<ticker>/<date>.parquet`, and
exposes `get_chain(ticker, date, source=...)` and `build_signal_panel(...)`,
which assembles the long panel the IC harness consumes.

## 4. The honest measurement protocol (in `options_ic.py`)

This is the gate every step in this project applies, and the reason STEP 17 did
not become a false positive. Before any backtest dollar figure is believed, the
signal must clear an information-coefficient test.

Compute the cross-sectional Spearman rank IC of each signal against the forward
one-month return, one value per rebalance date, using only data available at that
date. Report mean IC, the information ratio, the t-statistic, and a bootstrap
90% confidence interval on the mean. A signal is only real if its confidence
interval excludes zero, and it only matters if the mean clears +0.035. Spearman
ranks are used because they are immune to the reverse-split and stale-price data
errors that destroyed the dollar backtests in STEP 16. The harness self-test
plants a known signal and a pure-noise control and confirms it recovers the first
and rejects the second.

## 5. Strategy construction (turning signals into a book)

Assuming the composite clears the bar, the book is built the same way as the
existing equity composite, so it slots into the diversified portfolio rather than
replacing it.

Each rebalance, score every name in the point-in-time liquid universe with the
sign-oriented option composite, rank cross-sectionally, and form the book. The
long-only version holds the top quintile, equal weight, with the existing
200-day SPY trend filter as a crash gate. The market-neutral version goes long
the top quintile and short the bottom, which isolates the option signal from
market beta and is where option skew signals have historically been strongest.
Size positions by inverse volatility, rebalance monthly to keep option-data and
turnover costs down, and model realistic costs including the option bid-ask if
the signal is ever traded through options rather than the underlying.

The intended role is not a standalone 10%/quarter engine. It is a third
low-correlation book beneath the equity composite and the multi-asset trend
book. The mechanical lever that worked in STEP 11 was diversification across
low-correlation books, and an option-implied book is plausibly uncorrelated with
both a price-momentum book and a macro-trend book, so even a modest-IC option
composite can raise the COMBINED Sharpe. That is the realistic prize, a combined
book Sharpe meaningfully above the current ~0.85, not a 46%/year machine.

## 6. Realistic expectations and risks

Expected outcome if it works. A composite IC in the 0.04 to 0.06 range, which is
real and useful but still well under the 0.08 ceiling. As a third uncorrelated
book it could lift the diversified Sharpe from ~0.85 toward ~1.0 to 1.1 and lower
drawdown. It does not, on its own, reach 10%/quarter. Nothing in the public
options literature supports that target unlevered.

Honest risks. Option data is expensive and the cheap tiers are rate-limited, so
the pilot universe is small at first. Liquidity is concentrated, since only a few
hundred names have option markets deep enough to trust, which caps breadth. The
skew and vol-spread effects are well known and partly arbitraged, so realized IC
is usually at the low end of the published range. Trading the signal through
options adds wide bid-ask and greeks management, so the cleaner implementation is
to trade the UNDERLYING on an option-derived signal. And the data is survivorship
and look-ahead sensitive in the same way prices are, so the same point-in-time
discipline from STEP 16 applies.

## 7. Phased build plan

Phase 0, done this session. Three modules with offline self-tests:
`options_signals.py`, `options_ic.py`, `options_data.py`.

Phase 1, free wiring. On a machine with network, run
`from_yfinance` over the ~80 liquid names in `config.DEFAULT_UNIVERSE`, compute
the live composite, and store it daily. This costs nothing, confirms the pull and
schema against the real Yahoo chain, and begins accumulating a forward IV history
for the `iv_rank` and `vrp` terms.

Phase 2, paid pilot IC test. Get an Alpha Vantage key, pull `HISTORICAL_OPTIONS`
for 30 to 50 names across roughly 36 monthly dates, build the panel with
`build_signal_panel(source="alphavantage")`, and run `options_ic.report(...)`.
Decision gate, the same as every prior step. If the composite mean IC clears
+0.035 with a bootstrap interval excluding zero, proceed. If it sits at zero,
log it and stop, exactly as the Gemini sentiment path was closed in STEP 14b.

Phase 3, full backtest and integration. Only if Phase 2 passes. Stand up
ThetaData, extend the pull to the full point-in-time universe, rerun the IC, then
build the cross-sectional book and walk it forward with the existing
`walkforward_multiasset.py` machinery as a third book alongside equity composite
and macro trend. Report Sharpe and drawdown honestly, with the bootstrap and
parameter-robustness checks STEP 17 established as mandatory.

## 8. File map

`options_signals.py` computes the six signals and the sign-oriented composite
from a normalized chain. `options_data.py` sources chains from yfinance, Alpha
Vantage, ThetaData, or a mock, into one schema with disk caching, and builds the
signal panel. `options_ic.py` scores signals with the bootstrap-gated IC protocol
against the +0.035 bar. Run any module directly to see its self-test.
