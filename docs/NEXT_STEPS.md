# Next steps — prompt for the working assistant

You have internet and a working terminal. Read `HANDOFF.md` and
`data/strategy_log.md` first for full context, then execute the tasks below.
Work in loops, measure, log every experiment in `data/strategy_log.md`, and let
the numbers decide. The bar for a genuinely new edge is an information
coefficient clearly above 0.08, or a combined Sharpe clearly above the current
best (~0.94 equity, ~0.8-1.0 for the diversified book).

## Where the project stands (so you don't repeat work)
- Best equity strategy: `composite_strategy.py` (momentum + risk-adjusted
  momentum - overnight reversal, crash filter): 2006-2023 CAGR ~9.9%, Sharpe
  ~0.94, maxDD ~16.5%, ~2.4%/quarter.
- 2024-2026 out-of-sample: the equity edge DEGRADED to Sharpe ~0.60, beaten by
  SPY in 4 of 5 years. The core signal is weakening in current conditions.
- Crypto: composite IC +0.025, below the bar, all backtests lost money. Dead end.
- Wide single-stock universe (200 names): IC +0.022 and the Sharpe 1.15 is
  SURVIVORSHIP-BIASED (universe = names liquid as of 2023). Not trustworthy.
- The one real lever found: cross-asset diversification. Equity composite + a
  non-equity book (bonds/commodities/FX trend) lifts the COMBINED Sharpe via
  diversification (not new alpha). The all-5 inverse-vol book is ~0.78 in-sample
  and ~0.98 OOS, but the weights were chosen with hindsight, so it is not yet
  verified. Return is still stuck ~2-2.5%/quarter regardless.

The honest picture: we have pushed DOWNSIDE RISK down (drawdowns from ~-50% to
~-6%) but NOT pushed RETURN up (stuck ~2-2.5%/quarter, far below the 10% target).
Keep pushing, but measure honestly.

## TASK 0 — Unified full-timeline dataset + clean OOS split (do before any ML retrain)
Clarification: the composite and sector-ETF strategies are RULES-BASED (no fitted
parameters), so running them on 2024-2026 is already a valid current test, nothing
stale. This task is for the TRAINED models (RF/EV) and for full-timeline walk-forward.
- Build one continuous per-ticker series across the whole timeline. Preferred:
  pull the universe from yfinance for the full window (~2005-present); yfinance
  returns continuous, consistently-adjusted data, so there is no stitching seam.
  Keep FNSPID only for deep pre-2010 history and delisted names. If you must
  stitch FNSPID (<=2023) + yfinance (2024-2026), re-base at the join so adjusted
  levels are continuous.
- Then do a proper OOS split on the FULL timeline: train on everything up to a
  cutoff (e.g. <=2021), test untouched on 2022-2026, or walk it forward. This
  uses the whole history AND keeps a clean train/test split, and removes the
  "2023-trained model on 2024-2026" staleness for the ML models.
- Re-run the EV / RF models this way and report OOS Sharpe + maxDD on 2022-2026.

## TASK 1 — Progression chart (do this first, it is quick and the user wants it)
Build a simple chart so the user can see the progression at a glance.
- X axis: max drawdown (downside risk, %). Y axis: average return per quarter (%).
- One point per strategy tested, labelled, roughly in the order we built them:
  SPY buy-and-hold (~+2.5%/q, ~-50% DD), naive RF/EV equity (~0-1%/q, ~-33% DD),
  sector-ETF momentum (~+2%/q, ~-15% DD), composite (~+2.4%/q, ~-16.5% DD),
  composite OOS 2022-26 (~+1.4%/q, degraded), multi-asset diversified
  (~+2%/q, ~-6% DD). Pull the exact numbers from `data/strategy_log.md` and the
  `data/*_report.txt` files rather than guessing.
- Draw a dashed horizontal line at y = 10% labelled "target 10%/quarter" so the
  gap is visible. Ideal corner is top-left (high return, low drawdown).
- Use matplotlib, save to `data/progression_chart.png`, and also print the
  underlying table. Keep it clean and readable.

## TASK 2 — Rectify the survivorship bias
The wide-universe result is poisoned because `fnspid.liquid_universe(N)` ranks by
RECENT (2023) dollar volume, i.e. today's survivors.
- Fix: point-in-time selection. At each monthly rebalance date t, rank the
  universe by trailing ~60-day dollar volume computed using ONLY data up to t,
  take the top N, and require each name to have at least ~1 year of history
  before t. No forward information in the selection.
- Re-run the wide-universe cross-sectional composite with this point-in-time
  universe. Report the de-biased IC and Sharpe and compare to the biased version
  (IC 0.022, Sharpe 1.15). Expect the Sharpe to fall toward what the IC implies.
- Note in the log: delisting bias may remain if FNSPID excludes dead tickers;
  point-in-time liquidity is the part we can fix here. Trust the IC over the
  backtest Sharpe.

## TASK 3 — Gemini news sentiment (richer than word-counts)
There is a GEMINI_API_KEY in `.env`. Use model `gemini-3.1-flash-lite` via the
google-genai SDK to extract richer sentiment than the word-count baseline (which
had ~0 IC).

PILOT FIRST, then decide (do NOT burn multi-day quota up front). A clean IC needs
~4,000-5,000 calls over 2-3 days; instead run a ~480-call pilot today: ~30 liquid
tickers x ~16 months of 2022-2023, batching all of a ticker-month's headlines
into one call, with caching (key on ticker+month so re-runs do not re-spend) and
throttling under the rate limit. Compute the rough cross-sectional IC from the
pilot. DECISION GATE: if the pilot IC is clearly above ~0.10, it is worth scaling
to the full 2-3 day quota test; if it comes back near 0 like the word-counts did,
stop and log it. Sentiment is a long shot given every prior result, so let the
pilot number earn the full spend or not.
- Update `gemini_features.py` (or a new `gemini_sentiment.py`) to send each
  ticker's headlines+summaries to Gemini and return a structured score: an
  overall sentiment in [-1, +1], a confidence, and a few event flags (e.g.
  earnings surprise, guidance change, M&A, regulatory). Use response_schema /
  Pydantic so output is clean. Cache results and respect the free-tier rate limit.
- Build the per-ticker sentiment feature: equities from the FNSPID news archive
  (filter per ticker with `fnspid.extract_news`) or the live news; align to
  forward returns and compute the cross-sectional IC, the same way `ic_battery.py`
  scores everything.
- Decision rule: if the Gemini-sentiment IC clears ~0.08, it is a real new signal,
  add it to the composite and re-test the combined Sharpe. If it comes in near 0
  like the word-counts did, log it and move on. Report the number either way.
- SDK pattern (google-genai, confirmed working). Use `thinking_level="MINIMAL"`
  for speed/cost, and for scoring pre-fetched headlines you do NOT need the
  googleSearch tool (drop it; it adds latency and cost). Prefer structured JSON
  output via response_schema instead of streaming text:

  **Rate limits:** `gemini-3.1-flash-lite` free tier is capped at **500
  requests/day, 15 requests/minute, and 250k tokens/minute.** The FNSPID news
  archive is ~23 GB across millions of rows, so you will hit the daily cap long
  before you score the full archive. Plan for it:
  - Batch many headlines per ticker-period into ONE request (do not call per
    headline). Target ~50-100 headlines per call to stay well under the token
    cap per request.
  - Throttle to <=14 requests/minute (sleep ~4.3s between calls) to stay
    under the 15/min ceiling with headroom.
  - Cache every response to disk keyed by `hash(ticker+period+headlines)` so
    re-runs and interrupted runs do not re-spend quota.
  - Run in chunks across multiple days if needed; persist progress.

  **API key rotation:** The primary key is in `.env` as `GEMINI_API_KEY`. Up to
  three additional keys may be set as `GEMINI_API_KEY_2`, `GEMINI_API_KEY_3`,
  `GEMINI_API_KEY_4` to rotate through if you hit the 500/day cap on one key,
  giving an effective ~2000 requests/day. Never commit real keys to the repo.

  Implement a small key-pool that cycles to the next key on a 429 (quota
  exceeded) and resumes. Do NOT parallelize across keys to exceed 15/min total —
  the per-minute ceiling is per-project, treat the pool as a daily-quota
  expander, not a throughput multiplier.

  ```python
  import os, time, itertools, json, hashlib
  from google import genai
  from google.genai import types
  from pydantic import BaseModel

  KEYS = [k for k in [os.environ.get("GEMINI_API_KEY", ""),
          os.environ.get("GEMINI_API_KEY_2", ""),
          os.environ.get("GEMINI_API_KEY_3", ""),
          os.environ.get("GEMINI_API_KEY_4", "")] if k]
  _ki = itertools.cycle(range(len(KEYS)))

  def _client():
      return genai.Client(api_key=KEYS[next(_ki)])

  class Sentiment(BaseModel):
      score: float          # -1.0 (very bearish) .. +1.0 (very bullish)
      confidence: float     # 0..1
      events: list[str]     # e.g. ["earnings_beat","guidance_cut","M&A"]

  def score_headlines(ticker, headlines_text, cache_dir="data/gemini_cache"):
      os.makedirs(cache_dir, exist_ok=True)
      key = hashlib.sha256(f"{ticker}|{headlines_text}".encode()).hexdigest()[:16]
      cp = os.path.join(cache_dir, f"{ticker}_{key}.json")
      if os.path.exists(cp):
          return json.load(open(cp))
      for attempt in range(len(KEYS) * 2):
          try:
              resp = _client().models.generate_content(
                  model="gemini-3.1-flash-lite",
                  contents=[types.Content(role="user", parts=[types.Part.from_text(
                      text=f"Score the sentiment of these {ticker} headlines "
                           f"for the next 5-20 trading days.\n{headlines_text}")])],
                  config=types.GenerateContentConfig(
                      thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
                      response_mime_type="application/json",
                      response_schema=Sentiment,
                  ),
              )
              s = {"score": resp.parsed.score,
                   "confidence": resp.parsed.confidence,
                   "events": resp.parsed.events}
              json.dump(s, open(cp, "w"))
              time.sleep(4.3)   # <=14 req/min, under the 15/min ceiling
              return s
          except Exception as e:
              if "429" in str(e) or "quota" in str(e).lower():
                  continue   # rotate to next key
              raise
      raise RuntimeError("all keys exhausted for today")
  ```

  Batch headlines per ticker per period into one call, cache the JSON to disk
  (keyed by ticker+date hash) so re-runs do not re-spend the quota, and respect
  the free-tier rate limit (sleep between calls / cap calls per run).

## TASK 4 — Verify the diversified book honestly (carry-over)
The ~1.0 Sharpe of the multi-asset book used hindsight-chosen weights. Walk it
forward: at each rebalance set the asset weights from a trailing window only
(inverse-vol or risk-parity), with NO ex-post asset selection. Re-run OOS and
report the honest Sharpe and drawdown. Only then trust the ~1.0 figure.

## Guardrails (keep it real)
- Score every new signal's IC with `ic_battery.py` before trusting any backtest.
- Always: adjusted prices (`fnspid.load_prices(t, adjusted=True)`), realistic
  per-trade costs, a true out-of-sample split, report Sharpe AND maxDD.
- Risk control = volatility targeting, not stops or leverage (both tested:
  stops do not cap losses, leverage does not change Sharpe).
- Universe selection = point-in-time always (survivorship is the #1 way backtests
  lie).
- Log every experiment in `data/strategy_log.md` so nothing repeats.

## Framing
Treat the 0.08 IC and ~1.0 Sharpe as the high-water mark to beat, not a wall.
Most ideas will not clear it, discard fast and move on. The job is to find the few
that do (Gemini sentiment is the live candidate) and to verify the diversified
book honestly. Push the frontier, but report the real numbers.
