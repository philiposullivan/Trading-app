"""
Task 3 — Gemini news sentiment pilot (NEXT_STEPS.md).

PILOT SCOPE (per updated Task 3 instructions):
  ~30 liquid tickers x ~16 months (2022-2023) = ~480 Gemini calls.
  This is NOT a statistically decisive IC test (would need ~4000-5000 calls).
  It IS a decision gate: if pilot IC clearly > ~0.10, scale to full 2-3 day
  test; if near 0 like word-counts, stop and log.

PIPELINE:
  1. Pick 30 liquid tickers from FNSPID price files (fast: read last 250 rows
     of each price file, rank by median dollar volume).
  2. Extract their 2022-2023 news from the 22 GB FNSPID news archive
     (single streaming pass with fnspid.extract_news pattern).
  3. Group headlines by (ticker, month). Truncate to <=75 headlines per
     ticker-month to stay under the token cap per call.
  4. Call Gemini gemini-3.1-flash-lite with response_schema=Sentiment.
     - 4-key pool, rotate on 429.
     - Cache every response to data/gemini_cache/<ticker>_<hash>.json.
     - Throttle <=14 req/min (sleep 4.3s between calls).
     - Hard cap at MAX_CALLS=480 (15 req/min ceiling -> 34 min wall time).
  5. Align each month's score to the ticker's FORWARD monthly return.
  6. Compute cross-sectional IC (Spearman) averaged across months.
  7. Print + write report to data/gemini_pilot_report.txt.

DECISION GATE (per NEXT_STEPS.md Task 3):
  - pilot IC > ~0.10  -> worth scaling to full 2-3 day test
  - pilot IC near 0   -> stop, log, move on (just like word-counts)
"""

from __future__ import annotations
import os
# MUST overwrite (not setdefault) before any imports that pull config/fnspid.
# Shell $env:FNSPID_DIR can otherwise leak and point at data/sector_history.
os.environ['FNSPID_DIR'] = 'FNSPID'

import sys
import time
import json
import hashlib
import itertools
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from dotenv import load_dotenv

load_dotenv()  # picks up GEMINI_API_KEY from .env

from qtrading import config
from qtrading import fnspid

# --- Gemini SDK --------------------------------------------------------------
try:
    from google import genai
    from google.genai import types
    from pydantic import BaseModel, Field
except Exception as e:
    print(f"FATAL: google-genai / pydantic not available: {e}")
    sys.exit(1)


# === CONFIG =================================================================
MODEL = "gemini-3.1-flash-lite"
TICKER_POOL = 80                       # draw sample from this many liquid names
N_TICKERS = 50                         # actually score these many tickers
PILOT_START = "2022-01-01"
PILOT_END = "2023-12-31"               # 24 months of news -> score -> align fwd
MAX_HEADLINES_PER_CALL = 75            # well under token cap, ~50-100 target
MAX_CALLS = 1500                       # 3 working free-tier keys x 500/day
                                       # -> ~1.5k calls, ~max for one session day
SLEEP_S = 4.3                          # <=14 req/min, under 15/min ceiling
SANITY_PRINT_FIRST_N = 3              # print first N responses before batching
CACHE_DIR = Path("data/gemini_cache")
REPORT_PATH = Path("data/gemini_pilot_report.txt")
SCORES_PATH = Path("data/gemini_pilot_scores.csv")

KEYS = [k for k in [os.environ.get("GEMINI_API_KEY", ""),
        os.environ.get("GEMINI_API_KEY_2", ""),
        os.environ.get("GEMINI_API_KEY_3", ""),
        os.environ.get("GEMINI_API_KEY_4", "")] if k]
# Lazily-built per-key clients (built once, reused across calls).
_CLIENTS: list = [None] * len(KEYS)   # type: ignore
_ki = itertools.cycle(range(len(KEYS)))


class Sentiment(BaseModel):
    """Structured Gemini output. score in [-1,+1], confidence in [0,1].
    events must be SHORT TAGS (lowercase, snake_case), e.g.
    'earnings_beat', 'earnings_miss', 'guidance_up', 'guidance_down',
    'ma_rumor', 'ma_confirmed', 'regulatory_fine', 'regulatory_approval',
    'product_launch', 'product_recall', 'lawsuit', 'analyst_upgrade',
    'analyst_downgrade', 'insider_buy', 'insider_sell', etc.
    NEVER echo the input headlines themselves as events."""
    score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    events: list[str]


def _client_for(index: int):
    """Build and cache a client per key index. Avoids re-creating the
    genai.Client on every API call (which can leak state)."""
    if _CLIENTS[index] is None:
        _CLIENTS[index] = genai.Client(api_key=KEYS[index])
    return _CLIENTS[index]


def _next_keys(rotations: int):
    """Yield key indices in a rotating sequence across all keys."""
    seen = set()
    for _ in range(rotations):
        i = next(_ki)
        if i not in seen:
            seen.add(i)
        yield i


# Track which keys have been globally quota-exhausted this session;
# we skip them in subsequent cells to avoid wasting rotation attempts.
_DEAD_KEYS: set = set()


# === STEP A: pick liquid tickers ============================================
def pick_liquid_tickers(n, pool=None):
    """Top-n tickers by recent median dollar volume (FNSPID price files).
    If pool>n is provided, sample n from the top pool` to reduce being skewed
    by ETFs/index trackers (we want individual stocks that actually have
    FNSPID news coverage, not SPY/QQQ which the archive does not include)."""
    pool = pool or n
    print(f"[A] picking {n} liquid tickers (from top-{pool} by DV)...")
    files = sorted(config.FNSPID_PRICE_DIR.glob("*.csv"))
    scores = []
    # Exclude common ETFs/index trackers: FNSPID news archive has no headlines
    # for them, so they'd waste universe slots. Filter to single stocks.
    ETF_BLOCKLIST = {
        "SPY", "QQQ", "IWM", "DIA", "TQQQ", "SQQQ", "VOO", "VTI", "XLK", "XLF",
        "XLV", "XLE", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC", "EWZ",
        "EEM", "EFA", "USO", "GLD", "SLV", "TLT", "IEF", "SHY", "HYG", "LQD",
        "DBC", "UUP", "UNG", "VIX", "UVXY", "VXX", "AGG", "BND", "ARKK", "ARKG",
        "ARKW", "ARKF", "ARKQ", "ARKZ", "SOXX", "SMH", "XBI", "KWEB", "CWEB",
    }
    for i, p in enumerate(files):
        sym = p.stem.upper()
        if sym in ETF_BLOCKLIST:
            continue
        try:
            d = pd.read_csv(p, usecols=lambda c: c.lower() in ("close", "volume"),
                           nrows=250)
        except Exception:
            continue
        if d.empty or d.shape[1] < 2:
            continue
        d.columns = [c.lower() for c in d.columns]
        dv = (pd.to_numeric(d["close"], errors="coerce")
              * pd.to_numeric(d["volume"], errors="coerce")).median()
        if np.isfinite(dv) and dv > 0:
            scores.append((sym, float(dv)))
    scores.sort(key=lambda x: -x[1])
    top_pool = [s for s, _ in scores[:pool]]
    if n >= len(top_pool):
        chosen = top_pool
    else:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(top_pool), size=n, replace=False)
        chosen = [top_pool[i] for i in sorted(idx)]
    print(f"    picked {len(chosen)} tickers; first 12: {chosen[:12]}")
    return chosen


# === STEP B: extract 2022-2023 news ========================================
def extract_news_for_tickers(tickers, start, end):
    """Stream the 22 GB FNSPID news archive once, keep only rows for the
    requested tickers within [start, end]. Returns DataFrame with
    columns: date (datetime), ticker, headline."""
    print(f"[B] streaming FNSPID news archive for {len(tickers)} tickers "
          f"({start}..{end})...")
    wanted = {t.upper() for t in tickers}
    start_date = pd.Timestamp(start)
    end_date = pd.Timestamp(end)
    out = []
    chunksize = 200_000  # smaller chunks -> per-chunk progress prints
    reader = pd.read_csv(
        config.FNSPID_NEWS_CSV,
        usecols=["Date", "Article_title", "Stock_symbol"],
        chunksize=chunksize, dtype=str, on_bad_lines="skip",
        engine="c", low_memory=True)
    n_scanned = 0
    t0 = time.time()
    for n, chunk in enumerate(reader):
        n_scanned += len(chunk)
        chunk = chunk.dropna(subset=["Article_title", "Stock_symbol", "Date"])
        chunk["Stock_symbol"] = chunk["Stock_symbol"].str.upper().str.strip()
        sub = chunk[chunk["Stock_symbol"].isin(wanted)]
        if not sub.empty:
            d = pd.to_datetime(sub["Date"].str.replace(" UTC", "", regex=False),
                               errors="coerce", utc=True).dt.tz_localize(None)
            mask = (d >= start_date) & (d <= end_date)
            sub = sub.loc[mask].copy()
            if not sub.empty:
                out.append(pd.DataFrame({
                    "date": d[mask].values,
                    "ticker": sub["Stock_symbol"].values,
                    "headline": sub["Article_title"].astype(str).values,
                }))
        # Print progress every chunk (~every 18s) so the run never looks dead.
        if (n + 1) % 1 == 0:
            kept = sum(len(x) for x in out)
            print(f"    chunk {n+1}: scanned {n_scanned:,} rows, kept {kept:,} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["date", "ticker", "headline"])
    print(f"    done. {len(df):,} headlines for {df['ticker'].nunique()} tickers.")
    return df


# === STEP C: Gemini scoring =================================================
PROMPT_TMPL = (
    "You are a financial news sentiment engine. Score the following {ticker} "
    "news headlines for their expected price impact over the next 5-20 trading "
    "days. Return a single JSON object.\n\n"
    "HEADLINES (most recent at the bottom):\n{headlines}\n\n"
    "Score from -1.0 (very bearish) to +1.0 (very bullish). Set confidence in "
    "[0,1] (low if headlines conflict or are sparse).\n\n"
    "The `events` field MUST be short snake_case TAGS from this controlled "
    "vocabulary (only include tags that genuinely apply):\n"
    "  earnings_beat, earnings_miss, guidance_up, guidance_down,\n"
    "  ma_rumor, ma_confirmed, divestiture,\n"
    "  regulatory_fine, regulatory_approval, antitrust,\n"
    "  product_launch, product_delay, product_recall,\n"
    "  lawsuit_filed, lawsuit_settlement,\n"
    "  analyst_upgrade, analyst_downgrade, price_target_cut,\n"
    "  insider_buy, insider_sell, secondary_offering, buyback,\n"
    "  executive_change, restructuring, layoffs, guidance_withdrawn,\n"
    "  macro_warning, sector_headwind\n"
    "Do NOT echo input headlines as events. Use only these tags.\n"
)


def _cache_path(ticker, month_key, headlines_text):
    h = hashlib.sha256(f"{ticker}|{month_key}|{headlines_text}".encode()).hexdigest()[:16]
    return CACHE_DIR / f"{ticker}_{month_key}_{h}.json"


def score_call(ticker, month_key, headlines_text):
    """Single Gemini call with cache + key rotation on 429. Returns dict or None."""
    cp = _cache_path(ticker, month_key, headlines_text)
    if cp.exists():
        try:
            return json.loads(cp.read_text())
        except Exception:
            cp.unlink(missing_ok=True)

    prompt = PROMPT_TMPL.format(ticker=ticker, headlines=headlines_text)
    # Build a list of key indices to try this call, skipping dead keys
    live_indices = [i for i in range(len(KEYS)) if i not in _DEAD_KEYS]
    if not live_indices:
        print("  ! all keys globally marked dead; cannot continue")
        return None
    # Rotate so we start from a different key each call (round-robin balance)
    start = next(_ki) % len(live_indices)
    order = live_indices[start:] + live_indices[:start]
    last_err = None
    for key_idx in order:
        try:
            client = _client_for(key_idx)
            resp = client.models.generate_content(
                model=MODEL,
                contents=[types.Content(role="user",
                            parts=[types.Part.from_text(text=prompt)])],
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
                    response_mime_type="application/json",
                    response_schema=Sentiment,
                ),
            )
            parsed = resp.parsed
            out = {"score": float(parsed.score),
                   "confidence": float(parsed.confidence),
                   "events": list(parsed.events)}
            cp.write_text(json.dumps(out))
            return out
        except Exception as e:
            msg = str(e)
            last_err = e
            is_quota = ("429" in msg or "quota" in msg.lower()
                        or "RESOURCE_EXHAUSTED" in msg
                        or "depleted" in msg.lower())
            if is_quota:
                # Mark this key as globally dead for the rest of the session
                # (free-tier 500/day quota does not reset until midnight PT).
                if key_idx not in _DEAD_KEYS:
                    print(f"  ! key{key_idx+1} ({KEYS[key_idx][:12]}...) QUOTA "
                          f"depleted; marking dead for this session")
                    _DEAD_KEYS.add(key_idx)
                continue
            # transient errors: short retry
            time.sleep(2.0)
            continue
    if last_err is not None:
        print(f"  ! all live keys failed for {ticker}/{month_key}; "
              f"last_err: {str(last_err)[:150]}")
    return None  # all keys exhausted


def score_all(news_df, max_calls=MAX_CALLS):
    """For each (ticker, month) cell, batch headlines into one Gemini call."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    news_df = news_df.copy()
    news_df["ym"] = news_df["date"].dt.to_period("M").astype(str)
    cells = (news_df.groupby(["ticker", "ym"])
             .apply(lambda g: list(g["headline"]), include_groups=False)
             .reset_index(name="headlines"))
    # cap total cells at MAX_CALLS
    if len(cells) > max_calls:
        # keep a balanced subset: prefer cells with >=5 headlines, then truncate
        cells = cells[cells["headlines"].apply(len) >= 5]
        if len(cells) > max_calls:
            cells = cells.sample(max_calls, random_state=42).sort_values(
                ["ticker", "ym"]).reset_index(drop=True)
    print(f"[C] {len(cells)} (ticker, month) cells to score "
          f"(within cap of {max_calls}). "
          f"Wall time ~{len(cells)*SLEEP_S/60:.1f} min.")

    scores = []
    cache_hits = 0
    api_calls = 0
    t0 = time.time()
    for i, row in enumerate(cells.itertuples(index=False)):
        ticker, ym, headlines = row.ticker, row.ym, row.headlines
        # truncate to N newest headlines
        headlines = headlines[-MAX_HEADLINES_PER_CALL:]
        text = "\n".join(f"- {h}" for h in headlines)
        # check cache first (without counting as an API call)
        cp = _cache_path(ticker, ym, text)
        if cp.exists():
            cache_hits += 1
            try:
                s = json.loads(cp.read_text())
                scores.append({"ticker": ticker, "ym": ym, **s,
                               "n_headlines": len(headlines), "source": "cache"})
                if (i + 1) % 20 == 0:
                    print(f"  {i+1}/{len(cells)} (cache hit)  "
                          f"elapsed {time.time()-t0:.0f}s")
                continue
            except Exception:
                cp.unlink(missing_ok=True)
        # real API call
        s = score_call(ticker, ym, text)
        api_calls += 1

        # === SANITY CHECK: print first few real results before committing =====
        if api_calls <= SANITY_PRINT_FIRST_N and s is not None:
            print(f"  [sanity {api_calls}/{SANITY_PRINT_FIRST_N}] "
                  f"{ticker} {ym}: score={s['score']:+.3f} "
                  f"conf={s['confidence']:.2f} events={s.get('events', [])} "
                  f"n_headlines={len(headlines)}")
            if api_calls == SANITY_PRINT_FIRST_N:
                print("  [sanity done] -> proceeding with full batch")

        if s is not None:
            scores.append({"ticker": ticker, "ym": ym, **s,
                           "n_headlines": len(headlines), "source": "api"})
        else:
            print(f"  ! all keys exhausted at cell {i+1}, stopping early "
                  f"(probably all 4 quotas drained).")
            print(f"  ! To resume later (after quota reset), re-run this "
                  f"script; {cache_hits} cached cells will be reused.")
            break
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(cells)}  api={api_calls} cache={cache_hits}  "
                  f"elapsed {time.time()-t0:.0f}s  "
                  f"ETA {(len(cells)-i-1)*SLEEP_S/60:.1f}min")
        # period checkpoint: save partial scores so an interrupted run isn't lost
        if (i + 1) % 50 == 0 and scores:
            pd.DataFrame(scores).to_csv(SCORES_PATH, index=False)
        time.sleep(SLEEP_S)
    print(f"[C] done. {len(scores)} scores  "
          f"(api={api_calls}, cache={cache_hits})  "
          f"in {time.time()-t0:.0f}s")
    return pd.DataFrame(scores)


# === STEP D: align to forward returns + IC ==================================
def load_forward_returns(tickers, start, end):
    """Forward monthly returns: month-end close-to-close.
    We want score at month M (from month M's headlines) to predict month M+1
    return (i.e. next-month return)."""
    print(f"[D] loading forward monthly returns for {len(tickers)} tickers...")
    start_d = pd.Timestamp(start)
    end_d = pd.Timestamp(end) + pd.DateOffset(months=2)  # need fwd month too
    close = pd.DataFrame()
    for t in tickers:
        d = fnspid.load_prices(t, adjusted=True)
        if d.empty:
            continue
        d = d.loc[(d.index >= start_d) & (d.index <= end_d), "Close"]
        close[t] = d
    me = close.resample("ME").last()
    fwd = me.pct_change().shift(-1)
    print(f"    {fwd.shape[0]} months, {fwd.shape[1]} tickers with prices")
    return fwd


def cross_sectional_ic(scores_df, fwd_ret):
    """scores_df columns: ticker, ym, score, confidence.
    fwd_ret: DataFrame index=month-end date, columns=ticker, values=fwd return.
    For each month: rank scores vs fwd returns (Spearman).
    Return mean IC, IR (t-stat), n_months, stderr."""
    if scores_df.empty:
        return None
    # build score panel: rows=ym (period string), cols=ticker
    sp = scores_df.pivot_table(index="ym", columns="ticker", values="score")
    # convert fwd_ret columns/index to match
    fwd = fwd_ret.copy()
    fwd.index = fwd.index.to_period("M").astype(str)
    common_months = sp.index.intersection(fwd.index)
    if len(common_months) < 3:
        return {"mean_ic": None, "n_months": 0,
                "message": "insufficient common months"}
    ics = []
    for m in common_months:
        s = sp.loc[m].dropna()
        f = fwd.loc[m].reindex(s.index).dropna()
        common = s.index.intersection(f.index)
        if len(common) < 5:
            continue
        ic, _ = spearmanr(s.reindex(common), f.reindex(common))
        if np.isfinite(ic):
            ics.append(ic)
    if not ics:
        return {"mean_ic": None, "n_months": 0, "message": "no valid months"}
    arr = np.array(ics)
    mean_ic = float(arr.mean())
    stderr = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else float("nan")
    ir = float(mean_ic / stderr) if stderr > 0 else float("nan")
    return {"mean_ic": mean_ic, "ir": ir, "n_months": len(ics),
            "stderr": stderr, "ics_per_month": ics}


# === MAIN ===================================================================
def main():
    t0 = time.time()
    print("=" * 72)
    print("TASK 3 — GEMINI SENTIMENT PILOT")
    print(f"  scope: {N_TICKERS} tickers (sample from top-{TICKER_POOL} liquid)")
    print(f"         x ~24 months (2022-01..2023-12)")
    print(f"  cap : {MAX_CALLS} Gemini calls  @ {SLEEP_S}s throttle "
          f"(~{MAX_CALLS*SLEEP_S/60:.0f} min wall time)")
    print(f"  sanity: first {SANITY_PRINT_FIRST_N} responses printed before batching")
    print("=" * 72)

    # A. tickers
    tickers = pick_liquid_tickers(N_TICKERS, pool=TICKER_POOL)

    # B. news
    news_df = extract_news_for_tickers(tickers, PILOT_START, PILOT_END)

    # C. score
    scores_df = score_all(news_df, max_calls=MAX_CALLS)
    if scores_df.empty:
        print("no scores produced; aborting.")
        return
    scores_df.to_csv("data/gemini_pilot_scores.csv", index=False)
    print(f"[C] scores written to data/gemini_pilot_scores.csv ({len(scores_df)} rows)")

    # D. IC
    fwd = load_forward_returns(tickers, PILOT_START, PILOT_END)
    ic_res = cross_sectional_ic(scores_df, fwd)

    # Report
    print("\n" + "=" * 72)
    print("PILOT RESULT")
    print("=" * 72)
    if ic_res and ic_res.get("mean_ic") is not None:
        print(f"  Mean cross-sectional IC: {ic_res['mean_ic']:+.4f}")
        print(f"  IR (t-stat):             {ic_res['ir']:+.2f}")
        print(f"  Stderr:                  {ic_res['stderr']:.4f}")
        print(f"  N months:                {ic_res['n_months']}")
        print(f"  Bar to beat:             IC > +0.08 (decision gate > +0.10)")
        verdict = ("PASS — scale to full 2-3 day test"
                   if ic_res["mean_ic"] > 0.10
                   else ("BORDERLINE — consider follow-up"
                         if ic_res["mean_ic"] > 0.05 else
                         "FAIL — sentiment has no edge, log and move on"))
        print(f"  VERDICT: {verdict}")
    else:
        print(f"  insufficient data: {ic_res}")
        verdict = "INCONCLUSIVE"

    # Save report
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("=" * 72)
    lines.append("TASK 3 — GEMINI SENTIMENT PILOT (gemini-3.1-flash-lite)")
    lines.append("=" * 72)
    lines.append(f"Date: {dt.datetime.now():%Y-%m-%d %H:%M}")
    lines.append(f"Tickers: {N_TICKERS} liquid (top by recent DV)")
    lines.append(f"News window: {PILOT_START} to {PILOT_END}")
    lines.append(f"API calls (cap {MAX_CALLS}): "
                 f"{(scores_df['source']=='api').sum()} actual + "
                 f"{(scores_df['source']=='cache').sum()} cache hits")
    lines.append(f"Cells scored: {len(scores_df)}")
    lines.append("")
    if ic_res and ic_res.get("mean_ic") is not None:
        lines.append(f"Mean cross-sectional IC: {ic_res['mean_ic']:+.4f}")
        lines.append(f"IR (t-stat):             {ic_res['ir']:+.2f}")
        lines.append(f"Stderr:                  {ic_res['stderr']:.4f}")
        lines.append(f"N months:                {ic_res['n_months']}")
        lines.append("")
        lines.append("Per-month ICs: " + ", ".join(
            f"{x:+.3f}" for x in ic_res["ics_per_month"]))
        lines.append("")
        lines.append(f"Bar to beat: IC > +0.08 (decision gate > +0.10)")
        lines.append(f"VERDICT: {verdict}")
    else:
        lines.append(f"Insufficient data: {ic_res}")
    lines.append("")
    lines.append(f"Wall time: {(time.time()-t0)/60:.1f} min")
    REPORT_PATH.write_text("\n".join(lines))
    print(f"\n[D] report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
