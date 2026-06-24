"""
FNSPID local dataset access (offline, no network).

FNSPID ships two useful things:
  - Stock_price/full_history/<TICKER>.csv : per-ticker daily OHLCV, newest first.
  - Stock_news/nasdaq_exteral_data.csv    : ~23 GB news archive (Date,
    Article_title, Stock_symbol, ...), 2011-2023.

Price files are small and fast. The news archive is huge, so we stream it in
chunks and filter to the tickers we care about, using the local deterministic
word-counter (no Gemini, no rate limit) to turn titles into integer features.
"""

from __future__ import annotations

import pandas as pd

from qtrading import config


# --- Prices ------------------------------------------------------------------
def price_path(ticker):
    return config.FNSPID_PRICE_DIR / f"{ticker.upper()}.csv"


def has_prices(ticker):
    return price_path(ticker).exists()


def available_tickers(limit=None):
    if not config.FNSPID_PRICE_DIR.exists():
        return []
    names = sorted(p.stem for p in config.FNSPID_PRICE_DIR.glob("*.csv"))
    return names[:limit] if limit else names


def liquid_universe(top_n=200, recent_rows=250, verbose=True):
    """Rank every FNSPID ticker by recent median dollar volume, return the most
    liquid `top_n`. Reads only the recent rows of each file, so it is reasonably
    fast even over the full archive."""
    import numpy as np
    if not config.FNSPID_PRICE_DIR.exists():
        return []
    scores = []
    files = sorted(config.FNSPID_PRICE_DIR.glob("*.csv"))
    for n, p in enumerate(files):
        try:
            d = pd.read_csv(p, usecols=["close", "volume"], nrows=recent_rows)
        except Exception:
            continue
        if len(d) < recent_rows // 2:
            continue
        dv = (pd.to_numeric(d["close"], errors="coerce")
              * pd.to_numeric(d["volume"], errors="coerce")).median()
        if np.isfinite(dv) and dv > 0:
            scores.append((p.stem, float(dv)))
        if verbose and n % 1000 == 0 and n:
            print(f"  scanned {n}/{len(files)} tickers")
    scores.sort(key=lambda x: -x[1])
    return [s for s, _ in scores[:top_n]]


def load_prices(ticker, adjusted=False):
    """
    Return ascending OHLCV with capitalised columns and a DatetimeIndex.
    adjusted=True scales OHLC by the split/dividend adjustment factor
    (adj_close / close) so returns and momentum reflect total return, not raw
    price (important for dividend-paying ETFs).
    """
    path = price_path(ticker)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    need = ["date", "open", "high", "low", "close", "volume"]
    if not all(n in cols for n in need):
        return pd.DataFrame()
    df = df.rename(columns={cols["date"]: "Date", cols["open"]: "Open",
                            cols["high"]: "High", cols["low"]: "Low",
                            cols["close"]: "Close", cols["volume"]: "Volume"})
    if "adj close" in cols:
        df = df.rename(columns={cols["adj close"]: "AdjClose"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    df.index = df.index.tz_localize(None)
    keep = ["Open", "High", "Low", "Close", "Volume"]
    if "AdjClose" in df.columns:
        keep.append("AdjClose")
    df = df[keep].apply(pd.to_numeric, errors="coerce").dropna()
    df = df[~df.index.duplicated(keep="last")]
    if adjusted and "AdjClose" in df.columns:
        factor = df["AdjClose"] / df["Close"]
        for c in ["Open", "High", "Low"]:
            df[c] = df[c] * factor
        df["Close"] = df["AdjClose"]
    return df.drop(columns=[c for c in ["AdjClose"] if c in df.columns])


# --- News extraction ---------------------------------------------------------
def extract_news(tickers, out_csv=None, chunksize=200_000, max_chunks=None,
                 verbose=True):
    """
    Stream the FNSPID news archive and write a normalised headline/date/stock
    CSV for the requested tickers. Returns the path written (or None).
    """
    src = config.FNSPID_NEWS_CSV
    if not src.exists():
        if verbose:
            print(f"FNSPID news archive not found at {src}")
        return None

    out_csv = out_csv or (config.DATA_DIR / "fnspid_news.csv")
    wanted = {t.upper() for t in tickers}
    header_written = False
    kept = 0

    reader = pd.read_csv(
        src, usecols=["Date", "Article_title", "Stock_symbol"],
        chunksize=chunksize, dtype=str, on_bad_lines="skip",
        engine="c", low_memory=True)

    for n, chunk in enumerate(reader):
        chunk = chunk.dropna(subset=["Article_title", "Stock_symbol", "Date"])
        chunk["Stock_symbol"] = chunk["Stock_symbol"].str.upper().str.strip()
        sub = chunk[chunk["Stock_symbol"].isin(wanted)]
        if not sub.empty:
            out = pd.DataFrame({
                "headline": sub["Article_title"].astype(str),
                "date": pd.to_datetime(sub["Date"], errors="coerce", utc=True).dt.date,
                "stock": sub["Stock_symbol"],
            }).dropna(subset=["date"])
            out.to_csv(out_csv, mode="a", index=False, header=not header_written)
            header_written = True
            kept += len(out)
        if verbose and (n % 10 == 0):
            print(f"  scanned ~{(n + 1) * chunksize:,} rows, kept {kept:,}")
        if max_chunks and n + 1 >= max_chunks:
            break

    if verbose:
        print(f"Wrote {kept:,} headlines -> {out_csv}")
    return out_csv if kept else None
