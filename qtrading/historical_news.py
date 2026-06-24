"""
Historical news aligner -- the workaround for the "historical news is paywalled"
wall.

Reads a Kaggle-style news CSV (columns: headline, date, stock). If you have not
downloaded one yet, it writes a realistic MOCK file so the pipeline runs today;
drop a real dataset at the same path (or set HISTORICAL_NEWS_CSV in .env) and it
becomes a drop-in replacement.

For each (stock, date) group it:
  1. joins that day's headlines into one text block,
  2. sends them to the Gemini Pydantic extractor for integer word-count features,
  3. aligns to that stock's historical price from yfinance on/after that date,
  4. computes technical features and the +TP / -SL / horizon label,
  5. appends a fully labelled, news-enriched row to trades_log.csv.
"""

from __future__ import annotations

import random
import pandas as pd

from qtrading import config
from qtrading import data_ingest
from qtrading import features
from qtrading import gemini_features
from qtrading import store


# --- Mock dataset (stands in for a downloaded Kaggle CSV) --------------------
_BULLISH = [
    "{s} surges to record high as demand shatters expectations",
    "Analysts upgrade {s}, citing strong and confident guidance",
    "{s} rally continues after earnings beat tops forecasts",
    "{s} soars on breakthrough product launch",
    "{s} jumps as bullish momentum builds",
]
_BEARISH = [
    "Concerns grow over {s} as volatility spikes",
    "{s} slumps amid unclear outlook and weak sentiment",
    "{s} plunges on disappointing earnings miss",
    "Risks mount for {s} as analysts downgrade the stock",
    "{s} falls on fears of slowing growth",
]
_SHOCK = [
    "{s} announces surprise CEO change",
    "{s} faces SEC investigation over accounting",
    "{s} confirms merger talks with rival",
    "{s} hit by data breach, shares volatile",
    "{s} guidance cut triggers selloff",
]


def write_mock_csv(path, n_dates_per_ticker=45, seed=7):
    rng = random.Random(seed)
    end = pd.Timestamp.today().normalize()
    business_days = pd.bdate_range(end=end, periods=480)
    rows = []
    for ticker in config.WATCHLIST:
        dates = rng.sample(list(business_days), min(n_dates_per_ticker, len(business_days)))
        for d in dates:
            pools = rng.choices([_BULLISH, _BEARISH, _SHOCK], weights=[4, 4, 2],
                                k=rng.randint(3, 9))
            for pool in pools:
                headline = rng.choice(pool).format(s=ticker)
                stamp = d + pd.Timedelta(hours=rng.randint(8, 16))
                rows.append({"headline": headline,
                             "date": stamp.strftime("%Y-%m-%d %H:%M:%S"),
                             "stock": ticker})
    df = pd.DataFrame(rows).sort_values("date")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


# --- CSV loading / normalising ----------------------------------------------
def _pick(colnames, *candidates):
    lower = {c.lower(): c for c in colnames}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def load_news_csv(path):
    df = pd.read_csv(path, nrows=config.HISTORICAL_NEWS_MAX_ROWS)
    h = _pick(df.columns, "headline", "title", "news", "text")
    d = _pick(df.columns, "date", "datetime", "time", "published")
    s = _pick(df.columns, "stock", "ticker", "symbol", "company")
    if not (h and d and s):
        raise ValueError(
            "News CSV must contain headline, date and stock columns "
            f"(found: {list(df.columns)})")
    out = df[[h, d, s]].copy()
    out.columns = ["headline", "date", "stock"]
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.date
    out["stock"] = out["stock"].astype(str).str.upper().str.strip()
    return out.dropna(subset=["date", "headline", "stock"])


# --- Price alignment ---------------------------------------------------------
def _pos_on_or_after(df, target_date):
    for i, idx in enumerate(df.index):
        if idx.date() >= target_date:
            return i
    return None


# --- Main run ----------------------------------------------------------------
def run(force_synthetic=False, max_samples=None, use_llm=None, news_df=None,
        source="historical_news", verbose=True):
    """
    Align a news source to prices and write labelled rows.

    news_df: a pre-normalised frame with columns headline, date, stock (and
    optionally av_sentiment). If None, the Kaggle-style CSV at
    HISTORICAL_NEWS_CSV is loaded (a mock is generated if it does not exist).
    """
    if news_df is None:
        path = config.HISTORICAL_NEWS_CSV
        if not path.exists():
            if verbose:
                print(f"No news CSV at {path} -- writing a mock dataset to stand in.")
            write_mock_csv(path)
        news = load_news_csv(path)
    else:
        news = news_df.copy()
        news["date"] = pd.to_datetime(news["date"], errors="coerce").dt.date
        news["stock"] = news["stock"].astype(str).str.upper().str.strip()
        news = news.dropna(subset=["date", "headline", "stock"])

    has_av = "av_sentiment" in news.columns
    if use_llm is None:
        use_llm = config.has_api_key() and not gemini_features.DRY_RUN
    if verbose:
        mode = "Gemini extractor" if use_llm else "local word-counter (no API)"
        print(f"Loaded {len(news)} headlines. Feature extractor: {mode}")

    rows_out = []
    samples = 0
    hist_cache = {}

    # Group by stock then date so we pull each ticker's history only once.
    for ticker, tdf in news.groupby("stock"):
        if ticker not in config.WATCHLIST and config.category_for(ticker) == "unknown":
            # Still process, just tag category unknown.
            pass
        if ticker not in hist_cache:
            df = data_ingest.get_history(ticker, period="max", interval="1d",
                                         force_synthetic=force_synthetic)
            hist_cache[ticker] = features.add_indicators(df) if not df.empty else df
        df_ind = hist_cache[ticker]
        if df_ind is None or len(df_ind) < 70:
            continue

        for date, ddf in tdf.groupby("date"):
            if max_samples and samples >= max_samples:
                break
            i = _pos_on_or_after(df_ind, date)
            if i is None or i < 50 or i + config.HORIZON_DAYS > len(df_ind) - 1:
                continue
            if not features.features_ready(df_ind, i):
                continue

            label = features.label_at(df_ind, i, config.TAKE_PROFIT_PCT,
                                      config.STOP_LOSS_PCT, config.HORIZON_DAYS)
            if label is None:
                continue

            headlines = list(ddf["headline"].astype(str))
            text = "\n".join(headlines)
            news_feat = gemini_features.extract_features(text, len(headlines),
                                                         use_llm=use_llm)
            if has_av:
                av = pd.to_numeric(ddf["av_sentiment"], errors="coerce").mean()
                news_feat["av_sentiment_score"] = None if pd.isna(av) else round(float(av), 4)
            tech = features.feature_row(df_ind, i)
            ts = df_ind.index[i].strftime("%Y-%m-%d")
            row = features.assemble_row(ts, ticker, config.category_for(ticker),
                                        source, tech, label, news_feat)
            rows_out.append(row)
            samples += 1
        if max_samples and samples >= max_samples:
            break

    written = store.append_rows(rows_out)
    if verbose:
        pos = sum(r["target_hit"] for r in rows_out)
        rate = (pos / written * 100) if written else 0
        print(f"Wrote {written} news-enriched rows "
              f"(target_hit {pos}, {rate:.1f}%) -> {config.TRAINING_CSV}")
        print(f"Gemini calls used today: {gemini_features.calls_made_today()}"
              f"/{config.DAILY_CALL_CAP}")
    return written


if __name__ == "__main__":
    run()
