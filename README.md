# Quant Trading Research Framework

A from-scratch quantitative research framework that designs, validates, and combines systematic trading strategies under a strict anti-overfitting discipline. Every candidate signal has to clear the same statistical gate before it earns a place in the portfolio, and most do not.

The headline deliverable is a multi-strategy book that matches the long-run return of the S&P 500 at roughly half to one-third of the drawdown, with a markedly higher Sharpe ratio, validated out-of-sample with bootstrap confidence intervals.

The project began as a single LLM news-feature experiment and grew into a library of independent "books" (separate alpha sources) plus a universal validation harness that decides what is real and what is noise.

## Headline results

The validated product is an inverse-volatility combination of an equity-momentum book, a volatility-risk-premium book, and a strong-cluster insider book. Numbers below are from the framework's own backtests over the stated windows.

| Strategy and window | CAGR | Sharpe | Max drawdown |
| --- | --- | --- | --- |
| Multi-book combine, equity + VRP + insider (2018-2023, out-of-sample validated) | +11.3% | 1.49 | -11.4% |
| Equity + VRP core (long-run, robust across configs) | ~8-12% | 1.3-1.4 | under 25% |
| Composite equity book (2006-2023 backtest) | +9.9% | 0.94 | -16.5% |
| S&P 500 buy and hold (long-run reference) | ~10% | ~0.5-0.6 | up to -56% (2008) |

Read this as a risk-adjusted result. Over the tested windows the combine delivered S&P-like returns while cutting the worst-case drawdown from the index's -56% (2008) down to the -11% to -17% range, which is where the higher Sharpe comes from. The edge is in drawdown control and consistency rather than raw return in any single year. In a strong bull run such as 2022-2026 the S&P's raw return (Sharpe near 1.2 in that window) can exceed the book's, so this is not a promise to beat the index every year.

Honest framing on the moonshot. The original stretch goal was 10% per quarter (about 46% per year). That target was not reached and does not appear reachable from the data and execution available to this project at survivable risk. What is reached is a genuine, validated, risk-adjusted edge, with quarterly returns averaging roughly +2 to +2.9%, up-quarters near +3.9%, down-quarters near -3.2%, and about 85% of quarters positive.

## Why the results are credible: the gate

The most important file in the repository is `gate.py`. It is a universal decision gate that every signal must pass, and it is deliberately hard to pass.

For a cross-sectional signal it measures the information coefficient against forward returns. For a return stream it measures the Sharpe ratio. In both cases it adds a bootstrap confidence interval, a sub-period stability check (the edge must survive in independent slices of history, not just on average), and a seed-sensitivity check to catch results that depend on a lucky random draw. A self-test confirms the gate passes a planted real signal and fails pure noise.

This discipline is the whole point. Most candidate ideas were killed by the gate, which is why the few that survived are trustworthy rather than curve-fit.

## The book stack

Each book is an independent, economically-motivated source of return. They are combined by inverse volatility so no single book dominates.

| Book | What it harvests | Status |
| --- | --- | --- |
| Equity momentum | Cross-sectional 12-1 momentum composite with an overnight-reversal screen, on a point-in-time universe | Core, robust |
| Volatility risk premium | Selling defined-risk put spreads to harvest the gap between implied and realized vol | Core, robust across 27 configs |
| Strong-cluster insider | Long names with 4+ insiders buying in a 7-day window, market-neutral vs SPY | Diversifier, -0.37 correlation to momentum, lifts combine Sharpe 1.36 to 1.49 |
| Post-earnings drift (PEAD) | Market-neutral drift after earnings surprises | Optional, strong in-sample, faded out-of-sample |

The insider book is a good example of the method working. It first looked dead (noisy negative median), which traced to poor small-cap price data. On clean liquid-name prices the sign flipped positive, and a dose-response test confirmed it is real, the abnormal return rises monotonically with the number of insiders buying (+0.73% at 2+ insiders up to +2.23% at 4+). It is low-frequency and modest on its own, but its negative correlation to momentum makes it a genuine diversifier.

## What did not work, and why that matters

Reporting the failures is part of the credibility. The following were tested and ruled out or capped.

Machine learning on daily price and news data did not produce a durable cross-sectional edge. Leverage cannot lift the geometric return past about 13% because of financing cost and the volatility drag (variance penalty), so it trades return for ruinous drawdown rather than compounding faster. Crypto trend, carry, and intraday breadth books all failed the gate. Macro and CPI timing and monthly news-sentiment signals did not survive sub-period stability.

These are documented in full in the research log so the dead ends are not re-walked.

## Repository structure

Documentation, launchers, and archived scratch work live in their own folders. The strategy modules stay flat in the root because they import each other by name. Grouped by role:

```
Validation and combination
  gate.py                 universal signal gate (bootstrap CI, sub-period, seed stability)
  combine_engine.py       inverse-volatility combination of books
  deploy_sizer.py         leverage-to-drawdown sizing and book loader

Equity momentum core
  unified_prices.py       adjusted price builder
  wide_universe_pit.py    point-in-time universe (survivorship-bias correction)
  composite_strategy.py   momentum composite signal
  stacked_strategy.py     stacked book with vol targeting
  live_signal.py          deployable monthly picks generator

Books (alpha sources)
  vrp_book.py             volatility-risk-premium harvest
  vrp_robust.py           VRP robustness sweep
  pead_neutral.py         market-neutral post-earnings drift
  insider_strong_book.py  strong-cluster insider diversifier
  edgar345.py             SEC Form 345 bulk insider-purchase pipeline
  crypto_trend.py         crypto time-series momentum (tested, parked)
  trend_book.py           time-series momentum

Data pipelines
  data_ingest.py          price and news ingestion
  fnspid.py               FNSPID local dataset loader
  fundamentals.py         fundamentals fetch and features
  build_pit_cache.py      point-in-time cache builder

Experiments and analysis
  barbell_experiment.py   core + aggressive-sleeve risk/return frontier
  evaluate.py             out-of-sample evaluation harness
  walkforward.py          walk-forward testing

docs/                     project documentation
  DEPLOYMENT.md           how to run the live book
  ROADMAP_10PCT.md        the return-target roadmap and analysis
  options_strategy_design.md   options and VRP design notes
  HANDOFF.md, NEXT_STEPS.md    working notes
data/strategy_log.md      full chronological research log (46 steps)
launchers/                Windows .bat run scripts
archive/                  superseded diagnostic and scratch scripts
```

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env          # then put your real keys in .env (never commit this file)

python gate.py                # self-test: confirms the gate passes signal, fails noise
python barbell_experiment.py  # core + aggressive-sleeve frontier (needs the data caches)
python live_signal.py         # generate the current monthly equity picks
```

The gate self-test runs with no keys or data and confirms the core machinery works. The book and experiment scripts need the data caches described below.

## Data and keys

Large datasets are intentionally excluded from the repository and must be sourced or regenerated locally. The FNSPID price and news archive (about 30GB) goes in `FNSPID/` and is loaded by `fnspid.py`. Derived caches live under `data/` and are rebuilt by the ingestion scripts. SEC Form 345 insider data is pulled by `edgar345.py` directly from the SEC.

API keys (Alpha Vantage, Gemini) live in `.env`, which is git-ignored. Copy `.env.example` to `.env` and fill in your own keys. The free Alpha Vantage tier is limited to about 25 requests per day per key.

## Research log

`data/strategy_log.md` is the full chronological record of every approach tried across 46 documented steps, including the reasoning, the results, and why each idea was kept or killed. It is the most complete account of the project and the honest source of the numbers above.

## Disclaimer

This is a research and backtesting framework. It is not financial advice, and it contains no live trading or movement of money. Backtested results are not indicative of future performance, and several of the headline numbers carry caveats (short windows, survivorship tilt in some equity backtests) that are stated explicitly in the research log. Do your own due diligence before risking capital.
