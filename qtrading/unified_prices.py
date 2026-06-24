"""
Unified full-timeline price loader (Task 0 — NEXT_STEPS.md).

yfinance is the PRIMARY source for liquid currently-listed US equities: it
returns a continuously-adjusted OHLCV series from listing date through today
in a single call (e.g. AAPL 1980-12-12..2026-06-18, with AdjClose throughout
— no stitch seam at all). FNSPID is only used as a fallback for delisted
names that yfinance lacks, or for the project's 23GB news archive (which lives
in fnspid.extract_news(), not here).

This module is the single entry point for "give me a clean, full-timeline,
adjusted price series for X". It caches to data/unified/<TICKER>.csv so we
don't re-pull on every run, and refreshes daily.

Cache: data/unified/<TICKER>.csv     (one file per ticker, full timeline)
Cache: data/unified/_meta.json        (last refreshed date per ticker)

Usage:
    from qtrading import unified_prices as up
    df = up.load("AAPL", adjusted=True)        # full 1980..today
    df = up.load("AAPL", start="2014-01-01")   # sliced

Notes (per NEXT_STEPS.md Task 0):
  - adjusted=True -> total-return series (split + dividend adjusted via
    yfinance's AdjClose column, scaled into OHLC).
  - Use FNSPID only for deep pre-2010 history and delisted names. yfinance
    is the source of truth for everything it covers.
  - For tickers NOT in yfinance (very rare — defective tickers), we fall
    back to fnspid.load_prices() which reads the local archive.
"""
from __future__ import annotations

import os
# Force FNSPID_DIR relative to this project (some shells leave $env:FNSPID_DIR
# pointing at the 29-ticker data/sector_history subset).
os.environ['FNSPID_DIR'] = 'FNSPID'

import json
import datetime as dt
from pathlib import Path

import pandas as pd

from qtrading import config
from qtrading import fnspid

CACHE_DIR = config.DATA_DIR / "unified"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
META_PATH = CACHE_DIR / "_meta.json"


def _cache_path(ticker: str) -> Path:
    return CACHE_DIR / f"{ticker.upper()}.csv"


def _load_meta() -> dict:
    if META_PATH.exists():
        try:
            return json.loads(META_PATH.read_text())
        except Exception:
            return {}
    return {}


def _save_meta(meta: dict) -> None:
    META_PATH.write_text(json.dumps(meta, indent=2, default=str))


def _yf_pull(ticker: str, start: str = "1980-01-01") -> pd.DataFrame:
    """Pull yfinance daily OHLC from `start` (default gives full history)."""
    try:
        import yfinance as yf
    except Exception as e:
        print(f"  ! yfinance not available: {e}")
        return pd.DataFrame()
    try:
        df = yf.download(ticker, start=start, progress=False,
                         auto_adjust=False, threads=False)
    except Exception as e:
        print(f"  ! yfinance download failed for {ticker}: {e}")
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    # yfinance returns MultiIndex columns if a single ticker is passed as list.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    rename = {c: c.capitalize() for c in df.columns}
    df = df.rename(columns=rename)
    if "Adj close" in df.columns:
        df = df.rename(columns={"Adj close": "AdjClose"})
    if "Adj Close" in df.columns and "AdjClose" not in df.columns:
        df = df.rename(columns={"Adj Close": "AdjClose"})
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume", "AdjClose"]
            if c in df.columns]
    df = df[keep].apply(pd.to_numeric, errors="coerce").dropna()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def _fallback_fnspid(ticker: str) -> pd.DataFrame:
    """Fallback to FNSPID local archive for tickers yfinance lacks
    (typically delisted names). Note: FNSPID has no AdjClose column, so this
    returns raw OHLCV only."""
    return fnspid.load_prices(ticker, adjusted=False)


def load(ticker: str, adjusted: bool = False, start: str | None = None,
         end: str | None = None, refresh: bool = False) -> pd.DataFrame:
    """Load full yfinance-first history for one ticker.

    adjusted=True -> total-return series (split + dividend adjusted).
    start/end     -> inclusive date bounds ('YYYY-MM-DD' or None).
    refresh=True  -> bypass cache, re-pull yfinance end.

    Returns ascending OHLCV(+AdjClose) with a DatetimeIndex.
    """
    ticker = ticker.upper()
    cache = _cache_path(ticker)
    meta = _load_meta()

    today = dt.date.today()
    refresh_needed = (refresh or not cache.exists()
                      or ticker not in meta
                      or _parse_date(meta.get(ticker, "")).date() < today
                      or _cache_age_days(cache) > 1)

    if cache.exists() and not refresh_needed:
        try:
            df = pd.read_csv(cache, index_col="Date", parse_dates=True)
        except Exception as e:
            print(f"  ! corrupt cache for {ticker} ({e}); refreshing")
            cache.unlink(missing_ok=True)
            refresh_needed = True
            df = pd.DataFrame()
        # If parse_dates silently fell back to object dtype (some rows failed
        # to coerce), force-coerce and drop the bad rows.
        if not df.empty and not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, errors="coerce", utc=True)
            df = df[df.index.notna()]
            if not df.empty:
                df.index = df.index.tz_localize(None)
            else:
                refresh_needed = True
    else:
        df = pd.DataFrame()

    if df.empty or refresh_needed:
        # PRIMARY: yfinance. Falls back to FNSPID only if yfinance is empty.
        df = _yf_pull(ticker, start="1980-01-01")
        if df.empty:
            df = _fallback_fnspid(ticker)
        if df.empty:
            return pd.DataFrame()
        # Sanity-check before writing — yfinance can occasionally return a
        # truncated frame under rate-limiting; don't poison the cache.
        if len(df) < 50:
            print(f"  ! suspicious pull for {ticker} (rows={len(df)}); "
                  f"skipping cache write")
            return df
        df.to_csv(cache)
        meta[ticker] = dt.datetime.now().isoformat(timespec="seconds")
        _save_meta(meta)

    if adjusted and "AdjClose" in df.columns:
        # Build an adjusted OHLCV: scale OHLC by AdjClose/Close per row.
        factor = df["AdjClose"] / df["Close"]
        out = df.copy()
        for c in ["Open", "High", "Low"]:
            if c in out.columns:
                out[c] = out[c] * factor
        out["Close"] = out["AdjClose"]
        out = out.drop(columns=["AdjClose"])
    elif adjusted:
        # No AdjClose column: assume Close is already adjusted.
        out = df.copy()
    else:
        out = df.copy()
        if "AdjClose" in out.columns:
            out = out.drop(columns=["AdjClose"])

    out = out[~out.index.duplicated(keep="last")].sort_index()
    if start:
        out = out[out.index >= pd.Timestamp(start)]
    if end:
        out = out[out.index <= pd.Timestamp(end)]
    return out


def _parse_date(s: str):
    try:
        return pd.Timestamp(s)
    except Exception:
        return pd.Timestamp(0)


def _cache_age_days(path: Path) -> int:
    if not path.exists():
        return 9999
    return (dt.datetime.now() - dt.datetime.fromtimestamp(path.stat().st_mtime)).days


def oos_split(df: pd.DataFrame, cutoff: str = "2021-12-31"):
    """Split a daily dataframe into train (<=cutoff) and test (>cutoff).
    Default cutoff = 2021-12-31 -> train 2022-01-01 onward is untouched."""
    cut = pd.Timestamp(cutoff)
    train = df[df.index <= cut]
    test = df[df.index > cut]
    return train, test


if __name__ == "__main__":
    # Smoke test: which tickers extend cleanly to today?
    import sys
    tickers = sys.argv[1:] or ["AAPL", "MSFT", "NVDA", "COIN", "PLTR"]
    for t in tickers:
        df = load(t, adjusted=True)
        if df.empty:
            print(f"{t:6s}  EMPTY")
            continue
        print(f"{t:6s}  {len(df):5d} rows  {df.index.min().date()}..{df.index.max().date()}"
              f"  last_close={df['Close'].iloc[-1]:.2f}")
