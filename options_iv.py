"""
yfinance options-implied volatility features (point-in-time).

Sources: yfinance Ticker.options -> expiration dates, then
Ticker.option_chain(expiry) returns (calls_df, puts_df) with column
'impliedVolatility' (Black-Scholes IV per market strike).

Features extracted per snapshot:
  * atm_iv_call, atm_iv_put, atm_iv_avg  (filter to strikes within ±5% of spot)
  * iv_skew         (OTM put IV - ATM call IV, 25-delta approx via moneyness)
  * term_structure  (next-expiry IV - far-expiry IV, normal is positive)
  * VRP             (atm_iv_avg - realized_vol_20d)

Cache: data/options_iv/<ticker>.csv with columns
[date, expiry_near, expiry_far, spot, atm_iv_call, atm_iv_put,
 atm_iv_avg, iv_skew, term_structure, realized_vol_20d, vrp]

PIT: snapshots are taken at ~close of business each day the market is open.
The realized_vol_20d is computed from the same yfinance daily close series
ending on the snapshot date t (causal: only uses t-20 .. t prices).
"""
from __future__ import annotations
import os
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
os.environ.setdefault('FNSPID_DIR', 'FNSPID')

import warnings
warnings.filterwarnings('ignore')

import time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

CACHE_DIR = Path("data/options_iv")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ETF universe used by ic_battery (sector rotation layer). Also include SPY.
ETF_UNIVERSE = [
    "SPY", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLC",
]


def _realized_vol_20d(ticker_obj, spot_price, snapshot_date):
    """Compute 20-trading-day realized vol (annualized) using yfinance daily
    closes ending on snapshot_date (inclusive)."""
    try:
        end = pd.Timestamp(snapshot_date)
        start = end - pd.Timedelta(days=45)  # buffer for weekends/holidays
        hist = ticker_obj.history(start=start, end=end + pd.Timedelta(days=1),
                                  interval="1d", auto_adjust=False)
        if hist is None or len(hist) < 5:
            return np.nan
        rets = np.log(hist["Close"]).diff().dropna()
        if len(rets) < 5:
            return np.nan
        # Annualize: sqrt(252) for daily
        return float(rets.tail(20).std() * np.sqrt(252))
    except Exception:
        return np.nan


def _snapshot_iv(ticker, max_retries=2):
    """Pull a single snapshot of options IV for `ticker`. Returns dict of
    features or None if unavailable."""
    import yfinance as yf
    t = yf.Ticker(ticker)
    features = {
        "ticker": ticker,
        "date": datetime.utcnow().strftime("%Y-%m-%d"),
        "spot": np.nan, "atm_iv_call": np.nan, "atm_iv_put": np.nan,
        "atm_iv_avg": np.nan, "iv_skew": np.nan, "term_structure": np.nan,
        "realized_vol_20d": np.nan, "vrp": np.nan,
        "expiry_near": None, "expiry_far": None,
    }

    # Spot price
    try:
        spot = float(t.fast_info.get("last_price") or t.fast_info.get("lastPrice"))
    except Exception:
        try:
            spot = float(t.history(period="1d", interval="1d")["Close"].iloc[-1])
        except Exception:
            return None
    if not np.isfinite(spot) or spot <= 0:
        return None
    features["spot"] = spot

    # Expiries
    try:
        expiries = list(t.options)
    except Exception:
        expiries = []
    if len(expiries) < 1:
        return None
    features["expiry_near"] = expiries[0]
    if len(expiries) >= 4:
        # Pick ~3-month tenor if available, otherwise the longest
        features["expiry_far"] = expiries[3]
    elif len(expiries) >= 2:
        features["expiry_far"] = expiries[-1]

    # Near-expiry ATM IV + skew
    try:
        oc = t.option_chain(features["expiry_near"])
    except Exception:
        return None

    call_iv, put_iv = _extract_atm_iv(oc.calls, spot), _extract_atm_iv(oc.puts, spot)
    features["atm_iv_call"] = call_iv
    features["atm_iv_put"] = put_iv
    features["atm_iv_avg"] = float(np.nanmean([call_iv, put_iv])) if np.isfinite(call_iv) or np.isfinite(put_iv) else np.nan

    # Skew: OTM put IV (~0.95 moneyness) minus ATM call IV (~1.00 moneyness)
    otm_put_iv = _extract_iv_at_moneyness(oc.puts, spot, 0.95)
    atm_call_iv = _extract_iv_at_moneyness(oc.calls, spot, 1.00)
    if np.isfinite(otm_put_iv) and np.isfinite(atm_call_iv):
        features["iv_skew"] = float(otm_put_iv - atm_call_iv)

    # Term structure: far-expiry IV minus near-expiry IV (ATM avg)
    if features["expiry_far"]:
        try:
            oc_far = t.option_chain(features["expiry_far"])
            far_iv = float(np.nanmean([
                _extract_atm_iv(oc_far.calls, spot),
                _extract_atm_iv(oc_far.puts, spot),
            ]))
            if np.isfinite(far_iv) and np.isfinite(features["atm_iv_avg"]):
                features["term_structure"] = float(features["atm_iv_avg"] - far_iv)
        except Exception:
            pass

    # Realized vol (20d) and VRP
    rv = _realized_vol_20d(t, spot, features["date"])
    features["realized_vol_20d"] = rv
    if np.isfinite(features["atm_iv_avg"]) and np.isfinite(rv):
        features["vrp"] = float(features["atm_iv_avg"] - rv)

    return features


def _extract_atm_iv(opt_df, spot):
    """Median IV for strikes within ±5% of spot."""
    if opt_df is None or len(opt_df) == 0:
        return np.nan
    try:
        s = opt_df["strike"].astype(float)
        mask = (s >= spot * 0.95) & (s <= spot * 1.05)
        ivs = opt_df.loc[mask, "impliedVolatility"]
        ivs = ivs.replace([np.inf, -np.inf], np.nan).dropna()
        if len(ivs) == 0:
            return np.nan
        return float(ivs.median())
    except Exception:
        return np.nan


def _extract_iv_at_moneyness(opt_df, spot, target_moneyness):
    """Take IV at the strike nearest to spot * target_moneyness."""
    if opt_df is None or len(opt_df) == 0:
        return np.nan
    try:
        df = opt_df.copy()
        df["strike"] = df["strike"].astype(float)
        df["moneyness"] = df["strike"] / spot
        df["dist"] = (df["moneyness"] - target_moneyness).abs()
        df = df.dropna(subset=["impliedVolatility"])
        df = df[np.isfinite(df["impliedVolatility"])]
        if len(df) == 0:
            return np.nan
        # Take 3 closest and median them
        closest = df.nsmallest(3, "dist")
        return float(closest["impliedVolatility"].median())
    except Exception:
        return np.nan


def append_snapshot(ticker: str):
    """Pull today's options IV snapshot for ticker and append to daily cache
    CSV (one row per snapshot date).
    """
    cache = CACHE_DIR / f"{ticker}.csv"
    snap = _snapshot_iv(ticker)
    if snap is None:
        print(f"  ! no options snapshot for {ticker}")
        return None
    new_row = pd.DataFrame([snap])
    if cache.exists():
        try:
            old = pd.read_csv(cache, parse_dates=["date"])
            old = old[old["date"].dt.strftime("%Y-%m-%d") != snap["date"]]
            full = pd.concat([old, new_row], ignore_index=True)
        except Exception:
            full = new_row
    else:
        full = new_row
    full = full.sort_values("date").reset_index(drop=True)
    full.to_csv(cache, index=False)
    return snap


def snapshot_all(tickers=None):
    if tickers is None:
        tickers = ETF_UNIVERSE
    print(f"[options_iv] snapshotting {len(tickers)} tickers...")
    results = []
    for i, t in enumerate(tickers):
        snap = append_snapshot(t)
        if snap is not None:
            results.append(snap)
            print(f"  {t:5s} spot={snap['spot']:7.2f} atm_iv_avg={snap['atm_iv_avg']:.4f} "
                  f"skew={snap['iv_skew']:+.4f} term={snap['term_structure']:+.4f} "
                  f"rv20={snap['realized_vol_20d']:.4f} vrp={snap['vrp']:+.4f}")
        time.sleep(0.4)  # be polite to yahoo
    return results


def load_iv_history(ticker: str) -> pd.DataFrame:
    """Load the cached IV history for a ticker (daily snapshots)."""
    cache = CACHE_DIR / f"{ticker}.csv"
    if not cache.exists():
        return pd.DataFrame()
    df = pd.read_csv(cache, parse_dates=["date"])
    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    df = df.set_index("date")
    return df


if __name__ == "__main__":
    snaps = snapshot_all()
    print(f"\nSnapshots collected for {len(snaps)}/{len(ETF_UNIVERSE)} tickers")
    if snaps:
        # Save a summary too
        out = pd.DataFrame(snaps)
        out.to_csv(CACHE_DIR / "_last_snapshot.csv", index=False)
        print(f"\nLast snapshot summary written to {CACHE_DIR / '_last_snapshot.csv'}")
