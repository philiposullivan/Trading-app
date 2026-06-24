"""
Deterministic technical features and forward labelling.

These are computed purely from OHLCV history with no lookahead: every indicator
at row i uses only data up to and including row i. The label looks forward from
row i to decide whether the take-profit target was reached before the stop-loss
within the horizon. This is the part that turns price history into a supervised
dataset for the Random Forest.

It also defines the shared CSV schema used by all data-collection paths so every
row (backtest, historical-news, live) lines up in one trades_log.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --- Shared CSV schema -------------------------------------------------------
META_COLUMNS = ["timestamp", "asset_ticker", "asset_category", "source",
                "entry_price"]

TECH_FEATURE_COLUMNS = [
    "ret_1d", "ret_5d", "ret_20d", "volatility_20d", "rsi_14",
    "dist_from_ma10_pct", "dist_from_ma20_pct", "dist_from_ma50_pct",
    "ma20_above_ma50", "volume_ratio", "shock_events_20d", "gap_count_5d",
    "day_of_week", "month",
]

# Filled by the LLM extractor on the news paths; left blank in pure backtest.
# av_sentiment_score is an extra signal from Alpha Vantage (when that source is
# used); it stays blank for other sources.
NEWS_FEATURE_COLUMNS = [
    "confident_word_count", "hesitant_word_count", "shock_events_mentioned",
    "news_volume_24h", "news_sentiment", "av_sentiment_score",
]

LABEL_COLUMNS = [
    "target_hit", "exit_reason", "days_to_exit", "exit_price",
    "forward_max_return_pct", "forward_min_return_pct", "final_pnl_percentage",
]

ALL_COLUMNS = META_COLUMNS + TECH_FEATURE_COLUMNS + NEWS_FEATURE_COLUMNS + LABEL_COLUMNS


# --- Indicators --------------------------------------------------------------
def _rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def add_indicators(df):
    """Return df with technical feature columns added (daily OHLCV expected)."""
    out = df.copy()
    c = out["Close"].astype(float)
    dr = c.pct_change()

    out["ret_1d"] = c.pct_change(1) * 100
    out["ret_5d"] = c.pct_change(5) * 100
    out["ret_20d"] = c.pct_change(20) * 100
    out["volatility_20d"] = dr.rolling(20).std() * 100
    out["rsi_14"] = _rsi(c, 14)

    ma10 = c.rolling(10).mean()
    ma20 = c.rolling(20).mean()
    ma50 = c.rolling(50).mean()
    out["dist_from_ma10_pct"] = (c / ma10 - 1) * 100
    out["dist_from_ma20_pct"] = (c / ma20 - 1) * 100
    out["dist_from_ma50_pct"] = (c / ma50 - 1) * 100
    out["ma20_above_ma50"] = (ma20 > ma50).astype("Int64")

    if "Volume" in out.columns:
        vol20 = out["Volume"].rolling(20).mean()
        out["volume_ratio"] = out["Volume"] / vol20.replace(0, np.nan)
    else:
        out["volume_ratio"] = np.nan

    thr = dr.rolling(20).std() * 2
    out["shock_events_20d"] = (dr.abs() > thr).astype(float).rolling(20).sum()

    prev_close = c.shift(1)
    gap = ((out["Open"].astype(float) - prev_close).abs() / prev_close > 0.01)
    out["gap_count_5d"] = gap.astype(float).rolling(5).sum()

    out["day_of_week"] = out.index.dayofweek
    out["month"] = out.index.month
    return out


def feature_row(df_ind, i):
    """Extract the technical feature dict at integer position i."""
    row = df_ind.iloc[i]
    out = {}
    for col in TECH_FEATURE_COLUMNS:
        val = row.get(col, np.nan)
        out[col] = None if pd.isna(val) else float(val)
    return out


def features_ready(df_ind, i):
    """True if enough history exists at i for the long-window indicators."""
    return i >= 50 and not pd.isna(df_ind["ret_20d"].iloc[i])


# --- Forward labelling -------------------------------------------------------
def label_from_arrays(high, low, close, i, tp_pct, sl_pct, horizon):
    """Fast numpy labelling. high/low/close are 1-D arrays. Returns dict or None."""
    n = len(close)
    if i + horizon > n - 1:
        return None
    entry = float(close[i])
    if not np.isfinite(entry) or entry <= 0:
        return None

    tp_price = entry * (1 + tp_pct / 100.0)
    sl_price = entry * (1 - sl_pct / 100.0)
    a, b = i + 1, i + horizon + 1
    fwd_hi = high[a:b]
    fwd_lo = low[a:b]
    fwd_cl = close[a:b]

    target_hit = 0
    exit_reason = "timeout"
    exit_price = float(fwd_cl[-1])
    days_to_exit = len(fwd_cl)
    for k in range(len(fwd_cl)):
        if fwd_lo[k] <= sl_price:
            exit_reason, exit_price, days_to_exit, target_hit = "stop_loss", sl_price, k + 1, 0
            break
        if fwd_hi[k] >= tp_price:
            exit_reason, exit_price, days_to_exit, target_hit = "take_profit", tp_price, k + 1, 1
            break

    fwd_max = (float(fwd_hi.max()) / entry - 1) * 100
    fwd_min = (float(fwd_lo.min()) / entry - 1) * 100
    pnl = (exit_price / entry - 1) * 100
    return {
        "entry_price": round(entry, 6),
        "target_hit": int(target_hit),
        "exit_reason": exit_reason,
        "days_to_exit": int(days_to_exit),
        "exit_price": round(exit_price, 6),
        "forward_max_return_pct": round(fwd_max, 4),
        "forward_min_return_pct": round(fwd_min, 4),
        "final_pnl_percentage": round(pnl, 4),
    }


def label_at(df, i, tp_pct, sl_pct, horizon):
    """
    Look forward from row i. Entry is the close at i. Stop-loss is checked before
    take-profit each day (conservative). Returns None if there is not a full
    horizon of forward data (avoids right-censored labels).
    """
    return label_from_arrays(
        df["High"].to_numpy(dtype=float), df["Low"].to_numpy(dtype=float),
        df["Close"].to_numpy(dtype=float), i, tp_pct, sl_pct, horizon)


def blank_news_features():
    return {c: None for c in NEWS_FEATURE_COLUMNS}


def assemble_row(timestamp, ticker, category, source, tech, label, news=None):
    """Build a single CSV row dict in the canonical column order."""
    news = news or blank_news_features()
    row = {
        "timestamp": timestamp,
        "asset_ticker": ticker,
        "asset_category": category,
        "source": source,
        "entry_price": label.get("entry_price"),
    }
    row.update({c: tech.get(c) for c in TECH_FEATURE_COLUMNS})
    row.update({c: news.get(c) for c in NEWS_FEATURE_COLUMNS})
    for c in LABEL_COLUMNS:
        row[c] = label.get(c)
    return row
