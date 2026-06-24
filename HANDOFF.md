# Project handoff

## What this project is
An attempt to build a systematic trading strategy. The user's standing target is
**10-15% average quarterly return** with **low drawdown** and **no leverage, no
options**. The work spans ~25+ distinct approaches, rigorously backtested.

## The single most important conclusion (read first)
The 10-15%/quarter + low-drawdown target is **mathematically unreachable** with
daily public price/news data, long-only, unlevered. The proof is in
`data/impossibility_argument.txt`:
- Empirically, across 56 signal families, the cross-sectional information
  coefficient (IC) ceiling is ~0.06-0.08. The mega-composite of every positive
  signal reaches IC 0.062.
- Fundamental Law of Active Management: IR = IC x sqrt(Breadth). 10%/quarter
  (~46%/yr at ~12% vol) needs Sharpe ~3.8, which needs IC ~0.4 (have 0.06) or
  breadth ~3,750 independent bets/yr (have ~50 from 10 correlated sectors).
- The gap is ~5-7x and requires either non-public data (higher IC) or thousands
  of independent instruments / intraday signals (higher breadth). Leverage does
  not help (it leaves Sharpe unchanged); stops do not cap losses (verified:
  a 15% stop on a 4x book still drew down 95%). Vol-targeting is the only real
  risk control, and it lowers drawdown AND return together (Sharpe is fixed).

Do NOT relitigate this without new data. The two user targets (high return + low
drawdown) are incompatible because together they imply a Sharpe that does not
exist. Be honest about that every time it comes up.

## Best validated result
`composite_strategy.py` - sector-ETF rotation: signal = price momentum +
risk-adjusted momentum - overnight-reversal, top-3 sectors monthly, SPY 200d
crash filter, adjusted prices, 3bps/side.
- 2006-2023: **CAGR ~9.9%, Sharpe ~0.94, maxDD ~16.5%, ~2.4%/quarter.**
- Beats the S&P on a risk-adjusted basis (similar return, ~1/3 the drawdown,
  nearly double the Sharpe). This is the honest ceiling and a real, deployable
  result. It is NOT the 15%/quarter target.

Two genuinely real signals were found: overnight reversal (IC -0.081, the
strongest single signal) and risk-adjusted momentum. Everything else (stock
selection, ML/EV, ensembles, ARIMA, GARCH, pairs, breadth, compression,
crowding-reversal, lead-lag, macro regime, sentiment word-counts) added no
tradeable edge; several were rejected by the data.

## Open frontier (where to take it next)
**Crypto** is the only lever with a real chance at the return target, because it
adds breadth and is structurally less efficient (higher native momentum IC). But:
1. It cannot satisfy the low-drawdown constraint (crypto strategies carry 50-80%
   drawdowns; vol-targeting reduces that but also the return).
2. Survivorship bias is fatal if ignored - use point-in-time top-N by market cap,
   never today's top tokens over history.
3. Costs on alts are higher than ETFs, especially intraday.

`crypto.py` is built (vol-targeting is the default risk control) but UNTESTED
because this sandbox has no internet. See "Environment" below.

## What the next assistant should do
1. **Decision gate first.** On a machine WITH internet, run
   `python -c "import crypto; crypto.stage_daily_yf()"`. Read the crypto composite
   IC. If it is clearly above ~0.08, crypto has real signal -> build out the
   vol-targeted CCXT intraday book (`crypto.stage_intraday_ccxt`) and the RSS
   sentiment features (`crypto.sentiment_features`), with point-in-time universe.
   If IC ~0.06, crypto gave more volatility but not more signal - say so and stop.
2. **2025/2026 validation of the equity strategy.** Run the user's
   `pull_data_for_test.py` (now pulls the 11 SPDR sector ETFs + breadth, ~2.5y),
   then `FNSPID_DIR=data/sector_history python -c "import sectoretf; sectoretf.run('2024-06-01','2026-12-31')"`.
3. **Use `ic_battery.py` as the rapid test harness** for any new signal - it
   scores IC in seconds. Build only on signals with IC clearly above the ceiling.
4. **Risk control = vol-targeting**, never stops or leverage (proven empirically).
5. Keep `data/strategy_log.md` updated - it is the running experiment log.

## Environment constraints (critical)
- **No outbound internet** in the working sandbox: yfinance, CCXT, RSS, and model
  downloads all fail with HTTP 403 (proxy allowlists PyPI only). Verified
  repeatedly. Anything that pulls live data must run on the user's machine.
- **FNSPID** (local, `FNSPID/`): ~7,693 tickers + ETFs of daily OHLCV, 1999-2023.
  This is the price data for all equity backtests. It has NO crypto and ends 2023.
- **Live 2025/2026 data**: only 6 tickers (`data/live_prices_raw.csv`) plus 15
  days of news (`data/live_news.csv`), from the user's pull. Too few for
  cross-sectional tests; a wide pull is needed for current-conditions work.
- **Mount quirk**: the Linux sandbox copy of the project sometimes truncates
  files mid-write. Backtests were run by copying modules to /tmp and pointing
  FNSPID_DIR at a local copy. The canonical (user-facing) files are correct.
- `fnspid.load_prices(ticker, adjusted=True)` gives split/dividend-adjusted
  prices - use adjusted for returns/momentum.

## File map
Core data/infra: `config.py`, `fnspid.py` (price loader, adjusted support),
  `data_ingest.py`, `store.py`, `features.py` (indicators + labels).
Best strategy: `composite_strategy.py`. Sector momentum: `sectoretf.py`.
Signal research harness: `ic_battery.py` (56-signal IC battery),
  `signal_audit.py`, `innov2.py`, `loop_signals.py` (overnight/coherence/lead-lag),
  `flow_signals.py` (turn-of-month, gap/PEAD), `experiments.py` (per-stock, ARIMA,
  GARCH, pairs, sector momentum), `macro_regime.py`, `market_regime.py`,
  `volstrat.py` (vol-managed/trend).
Cross-sectional + EV: `panel.py`, `shortterm.py`, `ev_strategy.py` (incl.
  run_oos), `evaluate.py`, `walkforward.py`, `backtest.py`.
ML/news (early, mostly superseded): `gemini_features.py`, `historical_news.py`,
  `alpha_vantage_news.py`, `train_model.py`, `model_registry.py`,
  `train_models.py`, `infer_live.py`, `trade_live.py`, `main.py` (CLI).
Crypto (next frontier): `crypto.py`.
Live pulls: `pull_data_for_test.py` (user's, now ETF-enabled),
  `pull_universe.py`, `eval_live.py` (user's).
data/ outputs: `strategy_log.md` (research log), `impossibility_argument.txt`
  (the math), `innovation_loops_results.txt`, `walkforward_report.txt`,
  `projection_1000eur.txt`, `projection_100eur.txt`, plus regime/sizing/eval/
  leakage/ev reports, `trades_log.csv`, `random_forest.joblib`, live CSVs.
