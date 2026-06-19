# Multimodal LLM Paper-Trading Data Tool

A private, zero-cost research pipeline. It is really a **data-scraping and
feature-extraction tool**, not a live trader. It turns price history and news
into a labelled CSV (`data/trades_log.csv`) that you can train an explainable
Random Forest on.

The design follows two phases:

1. **Phase 1 (data generation).** Gemini acts as a *deterministic linguistic
   feature extractor*, not a decision-maker. It reads headlines and returns only
   integer word-counts (confident words, hesitant words, shock events) plus a
   sentiment label, forced into shape with a Pydantic schema. Deterministic
   technical features come straight from the price data. The label
   (`target_hit`) comes from what the price *actually did* next, so it is
   ground truth, not an opinion.
2. **Phase 2 (rule extraction).** A Random Forest learns which feature values
   and thresholds actually preceded a winning move, and reports them in plain
   feature-importance and hit-rate-by-threshold tables.

## How it works

```
 price history (yfinance) ─┐
                           ├─► technical features ─┐
 news source ──────────────┘                       ├─► trades_log.csv ─► Random Forest
   - mock / Kaggle / FNSPID CSV                     │
   - Alpha Vantage (by date range)   ─► Gemini ─────┘
   - yfinance current headlines         word-counts
                                                     ▲
                          forward price move ────────┘  (target_hit label)
```

Every news source is normalised to `headline, date, stock` and funnelled through
one aligner. The aligner only emits a row once enough future price data exists to
label it, so there is never a look-ahead leak.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env        # then put your real keys in .env
python main.py demo         # offline end-to-end test, no keys or network needed
```

`demo` runs the whole pipeline on synthetic data and trains a model, so you can
confirm the plumbing before spending any API calls. The numbers are meaningless
(random data) but they prove every stage works.

Then, on your own machine (which has internet, unlike a sandbox):

```bash
python main.py backtest     # thousands of technical-only rows from price history
python main.py historical   # align a news CSV (or the auto-generated mock) + label
python main.py alpha        # pull Alpha Vantage news by date range + label
python main.py train        # train the Random Forest and print the rules
python main.py status       # dataset size, class balance, API usage
```

## Commands

| Command | What it does | Needs |
| --- | --- | --- |
| `demo` | Offline synthetic run of the full pipeline | nothing |
| `backtest` | Technical features + labels from price history | FNSPID or internet |
| `evaluate` | Real out-of-sample test + 100 euro simulation across horizons | FNSPID |
| `regime` | Stress test across bear/chop/bull years (saves regime_report.txt) | FNSPID |
| `leaktest` | Leakage audit: purge, label permutation, non-overlap | FNSPID |
| `fnspidnews` | Extract FNSPID news for the watchlist, align, label | FNSPID |
| `historical` | Align news CSV at `HISTORICAL_NEWS_CSV` (mock if absent) | Gemini key (optional) |
| `alpha` | Pull Alpha Vantage news, align, label | internet, AV key |
| `yfnews` | Snapshot current yfinance headlines (forward seed) | internet |
| `train` | Train Random Forest on `trades_log.csv` | nothing |
| `status` | Show dataset and API-usage summary | nothing |

Useful flags: `--tickers AAPL,BTC-USD`, `--synthetic` (force offline data),
`--max-samples 500` (cap news rows per run).

## FNSPID offline workflow (recommended)

If you have the FNSPID dataset folder, the whole pipeline runs offline with no
network and no API keys. Point `FNSPID_DIR` in `.env` at the folder. It provides:

- per-ticker daily price history in `Stock_price/full_history/<TICKER>.csv`
  (used automatically by `backtest` and `evaluate`),
- a ~23GB news archive in `Stock_news/`, filtered per ticker by `fnspidnews`
  using the free local word-counter (no Gemini, no rate limit).

Recommended first run:

```bash
python main.py evaluate     # real out-of-sample test + 100 euro simulation
```

This needs no keys and answers the real question directly: trained on older data
and tested on a held-out recent slice, does the model beat chance, and how would
100 euro have done at the 1-day, 2-day, 1-week, and 2-week horizons.

### Target scaling

A single fixed target is wrong for multi-horizon work. +10% is impossible in a
day and ordinary over two weeks, which makes short horizons all zeros. `evaluate`
therefore scales the target with the square root of the horizon. With the
defaults (`EVAL_TP_BASE=2.5`, `EVAL_SL_BASE=2.0`) the targets are roughly +2.5%
at 1 day, +3.5% at 2 days, +5.6% at 1 week, and +7.9% at 2 weeks. Tune these in
`.env`. For a stocks model keep them modest. For a crypto-only model you can push
them much higher.

### A note on early results

On a six-year slice of large-cap stocks, trained through 2022 and tested on 2023,
the model showed out-of-sample ROC-AUC around 0.77 to 0.79 and the 100 euro pot
grew at the longer horizons. Treat this with heavy caution. It is a single test
period, 2023 was a strong up-year, and no fees or slippage are modelled. It is
leak-free and real, but it needs testing across bear and flat regimes before it
means anything. This is the kind of claim the tool is built to check, not to
trust on one run.

## The dataset (`data/trades_log.csv`)

Each row is one decision point on one ticker on one date.

- **Identity:** `timestamp, asset_ticker, asset_category, source, entry_price`
- **Technical features (always filled):** `ret_1d, ret_5d, ret_20d,
  volatility_20d, rsi_14, dist_from_ma10/20/50_pct, ma20_above_ma50,
  volume_ratio, shock_events_20d, gap_count_5d, day_of_week, month`
- **News features (filled on news paths only):** `confident_word_count,
  hesitant_word_count, shock_events_mentioned, news_volume_24h, news_sentiment,
  av_sentiment_score`
- **Label / paper-trade outcome:** `target_hit, exit_reason, days_to_exit,
  exit_price, forward_max_return_pct, forward_min_return_pct,
  final_pnl_percentage`

Rows from different sources share this schema, so backtest rows (no news) and
news rows stack into one table. The trainer fills missing news columns with 0.

## Tuning

Edit `.env` (see `.env.example`):

- **Label rule.** `TAKE_PROFIT_PCT`, `STOP_LOSS_PCT`, `HORIZON_DAYS`. Defaults are
  a reachable 10% / 7% / 5 days. Your original idea of +25% within 3 days is set
  here too, but be warned it almost never triggers outside volatile crypto, which
  leaves the dataset nearly all zeros and gives the model nothing to learn.
- **Watchlist.** 20 diversified tickers across mega-cap tech, high-volatility
  growth, defensive value, and crypto are built in (see `config.py`). Override
  with `WATCHLIST=` in `.env`. `asset_category` is written as a feature so the
  model can learn that the same number means different things per asset type.
- **Model.** `GEMINI_MODEL` defaults to `gemini-3-flash` (the free multimodal
  model as of mid-2026). Set it to whatever your key can access.

## Honest limitations

- This is a research and data-collection tool. It is **not financial advice** and
  there is no live trading or money movement anywhere in it.
- An LLM reading headlines or charts is not a reliable price predictor. The value
  here is the *structured dataset*, plus the Random Forest's verdict on whether
  any of these features actually carry signal. They may well not.
- **Historical news is the hard part.** Free APIs do not serve point-in-time news
  for arbitrary past dates. Workarounds: a downloaded Kaggle/FNSPID CSV (drop it
  in and point `HISTORICAL_NEWS_CSV` at it), or Alpha Vantage's free tier (25
  requests/day, 5/min, but ~1000 articles per call). Technical features and labels
  have no such limit and backtest instantly over years.
- Synthetic-fallback data is for offline testing only. Real signal needs real
  price and news data, which means running it on a connected machine.

## Getting enough data for Phase 2

- `backtest` gives you thousands of technical-only rows immediately.
- `alpha` and `historical` add the news-enriched rows, which are the unique part.
- Run `historical`/`alpha`/`yfnews` once a day (about 20 to 30 Gemini calls,
  far under the free cap). A month of daily runs yields roughly 600 to 900
  news rows on top of the backtest base.
- To automate, schedule `python main.py alpha && python main.py train` daily.

## Next sources to add later

`config.py` already routes any normalised `headline/date/stock` frame through the
aligner, so adding a source is small. Candidates: **FNSPID** (1999 to 2023, free,
export to CSV and drop in) and **GDELT** (2015 to present, free via BigQuery).
#   T r a d i n g - a p p  
 