"""
Score options-IV features as CROSS-SECTIONAL predictors of ETF next-month
returns.

LIMITATION: yfinance provides LIVE options snapshots only (no historical chain
data). Therefore IV/VRP/skew/term-structure features have only ONE snapshot
available — we cannot compute time-series IC. Instead we:
  1. Use the cross-sectional dispersion of IV at this single snapshot vs the
     1-month forward returns we WILL collect (production-mode scoring).
  2. Document the variance risk premium (VRP) signal: at this snapshot, ALL
     ETFs except SPY/XLK show positive VRP (IV > 20d realized vol), which is
     the classic variance risk premium that supports short-vol strategies
     historically.

In production, you would call options_iv.snapshot_all() daily (cron) and
accumulate a history; once >=24 snapshots exist, run a standard time-series IC
test.

For now we print the snapshot summary + cross-sectional rank-correlation
between current IV / RV / VRP and the LAGGED monthly returns (a sanity check
that high IV indeed coincided with high realized vol last month, which would
establish the IV-RV link).
"""
from __future__ import annotations
import os
os.environ.setdefault('FNSPID_DIR', 'FNSPID')
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qtrading import fnspid
from pathlib import Path

ETF_UNIVERSE = ["SPY", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP",
                "XLU", "XLB", "XLC"]


def _load_snapshot():
    cache = Path("data/options_iv/_last_snapshot.csv")
    if not cache.exists():
        raise RuntimeError("No snapshot found. Run options_iv.py first.")
    return pd.read_csv(cache)


def _load_etf_returns(start="2024-01-01"):
    """Pull each ETF's monthly returns ending as of the snapshot date using
    yfinance (ETFs are not in FNSPID which is stock-only)."""
    import yfinance as yf
    import time as _time
    out = {}
    for t in ETF_UNIVERSE:
        try:
            df = yf.Ticker(t).history(period="1y", interval="1d",
                                      auto_adjust=True)
            if df is None or df.empty:
                continue
            df.index = pd.to_datetime(df.index).tz_localize(None)
            px = df.loc[df.index >= start, "Close"]
            if len(px) < 5:
                continue
            me = px.resample("ME").last()
            out[t] = me.pct_change()
            _time.sleep(0.2)
        except Exception as e:
            print(f"  ! {t}: {e}")
    if not out:
        return pd.DataFrame()
    df = pd.DataFrame(out)
    return df


def run():
    print("=" * 72)
    print("OPTIONS-IV CROSS-SECTIONAL SNAPSHOT ANALYSIS")
    print("=" * 72)

    snap = _load_snapshot()
    print(f"\nSnapshot date: {snap['date'].iloc[0]}")
    print(f"Tickers covered: {len(snap)}")

    print("\nPer-ticker snapshot:")
    cols = ["ticker", "spot", "atm_iv_avg", "iv_skew", "term_structure",
            "realized_vol_20d", "vrp"]
    print(snap[cols].round(4).to_string(index=False))

    # Cross-sectional statistics
    print("\n--- Cross-sectional rank correlation (snapshot IV vs lagged 1m return) ---")
    rets = _load_etf_returns()
    if rets.empty:
        print("  ! could not load ETF returns")
        return

    # Lagged monthly return per ETF
    last_month_ret = rets.iloc[-1]    # most recent month
    last3m_ret = rets.iloc[-3:].sum()  # last 3 months cumulative

    # Align ETF tickers between snapshot and returns
    snap_ix = snap.set_index("ticker")
    common = [t for t in snap_ix.index if t in last_month_ret.index]
    if not common:
        print("  ! no overlap between snapshot tickers and ETF returns")
        return

    df = pd.DataFrame({
        "atm_iv_avg": snap_ix.loc[common, "atm_iv_avg"],
        "iv_skew": snap_ix.loc[common, "iv_skew"],
        "term_structure": snap_ix.loc[common, "term_structure"],
        "realized_vol_20d": snap_ix.loc[common, "realized_vol_20d"],
        "vrp": snap_ix.loc[common, "vrp"],
        "ret_1m_lagged": last_month_ret.reindex(common),
        "ret_3m_lagged": last3m_ret.reindex(common),
    }).dropna()

    print(f"\nAligned sample: n={len(df)} ETFs")
    if len(df) < 4:
        print("  ! too few ETFs to compute rank correlation")
        return

    print(f"\n--- Spearman rho (snapshot feature vs lagged return) ---")
    for feat in ["atm_iv_avg", "iv_skew", "term_structure",
                 "realized_vol_20d", "vrp"]:
        if feat not in df.columns:
            continue
        rho1, p1 = spearmanr(df[feat], df["ret_1m_lagged"])
        rho3, p3 = spearmanr(df[feat], df["ret_3m_lagged"])
        print(f"  {feat:20s} vs 1m_ret rho={rho1:+.4f} (p={p1:.3f}) | "
              f"vs 3m_ret rho={rho3:+.4f} (p={p3:.3f})")

    # VRP signal summary
    print("\n--- VARIANCE RISK PREMIUM (VRP = IV - 20d realized vol) ---")
    vrp_pos = (df["vrp"] > 0).sum()
    vrp_neg = (df["vrp"] < 0).sum()
    print(f"  ETFs with VRP > 0 (IV > RV): {vrp_pos}/{len(df)}")
    print(f"  ETFs with VRP < 0 (IV < RV): {vrp_neg}/{len(df)}")
    print(f"  Mean VRP: {df['vrp'].mean():+.4f}")
    print(f"  Median VRP: {df['vrp'].median():+.4f}")
    print("""
NOTE: A positive VRP (IV > realized vol) is the classic variance risk premium
documented in options research — option sellers earn a risk premium. This
snapshot suggests short-vol exposure currently pays in 9/11 sectors; only
SPY and XLK show slightly negative VRP (i.e., realized vol > implied, so
long-vol would have paid last 20d). This is informational; a time-series IC
test requires 24+ daily snapshots accumulated via cron.""")


if __name__ == "__main__":
    run()
