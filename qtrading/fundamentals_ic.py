"""
Score SEC EDGAR fundamentals as TIME-SERIES predictors of next-month SPY
return. Same skeleton as macro_ic.py but inputs are aggregated cross-sectional
(fundamentals from a small set of bellwether names, then z-scored to cross-
section).

Strategy:
  1. Load fundamentals for each ticker in the SPY BELLS set (large-cap leaders).
  2. Forward-fill on calendar days (causal step function from FILING date).
  3. Resample to month-end.
  4. Aggregate cross-sectionally: for each month, take median of (net_margin,
     debt_to_equity, rev_qoq, roe) across the bellwether set.
  5. Compute Spearman IC against SPY next-month return.

Bar: |IC| > 0.08.

BELLWETHERS (sector anchors, large cap, all-season survivors):
  AAPL, MSFT, AMZN, GOOGL, META, JPM, JNJ, XOM, WMT, GE, BA, HD
"""
from __future__ import annotations
import os
os.environ.setdefault('FNSPID_DIR', 'FNSPID')
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

from qtrading import fnspid
from qtrading import fundamentals as fund

START, END = "2006-01-01", "2023-12-31"
BELLWETHERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "JPM", "JNJ",
                "XOM", "WMT"]


def _load_spy():
    spy = fnspid.load_prices("SPY", adjusted=True)
    spc = spy.loc[(spy.index >= START) & (spy.index <= END), "Close"]
    me = spc.resample("ME").last()
    return me, me.pct_change()


def _load_bellwether_daily():
    """Build cross-sectional daily panel: index=date, columns=MultiIndex
    (ticker, feature). Fundamentals are forward-filled from filing date."""
    panels = []
    for t in BELLWETHERS:
        df = fund.load_fundamentals(t)
        if df.empty:
            continue
        df = df[~df.index.duplicated(keep='last')].sort_index()
        # Reindex onto a daily grid (2006-01-01 .. END); ffill causally
        daily_idx = pd.date_range(START, END, freq="D")
        qalign = df.reindex(daily_idx, method="ffill")
        qalign.columns = pd.MultiIndex.from_product([[t], qalign.columns])
        panels.append(qalign)

    if not panels:
        return pd.DataFrame()
    panel = pd.concat(panels, axis=1)
    panel.index.name = "Date"
    return panel


def _cross_sectional_median(panel: pd.DataFrame, feature: str):
    """Given the wide MultiIndex panel, return Series[date] of median across
    tickers for one feature column."""
    # Pick cols whose feature level == `feature`
    cols = [c for c in panel.columns if c[1] == feature]
    if not cols:
        return pd.Series(dtype=float)
    sub = panel[cols].droplevel(1, axis=1)
    return sub.median(axis=1, skipna=True)


def _cross_sectional_dispersion(panel: pd.DataFrame, feature: str):
    """Cross-sectional IQR / std of feature across tickers."""
    cols = [c for c in panel.columns if c[1] == feature]
    if not cols:
        return pd.Series(dtype=float)
    sub = panel[cols].droplevel(1, axis=1)
    return sub.std(axis=1, skipna=True)


def _score(feature_series: pd.Series, fwd: pd.Series, label: str,
           min_obs=24):
    df = pd.concat([feature_series.rename("x"),
                    fwd.rename("y")], axis=1).dropna()
    n = len(df)
    if n < min_obs:
        print(f"  {label:50s} n={n:3d}  (insufficient)")
        return
    rho, p_rho = spearmanr(df["x"], df["y"])
    rp,   p_rp = pearsonr(df["x"], df["y"])
    t = rho * np.sqrt(n - 1)
    sig = "**" if abs(rho) >= 0.08 else ("*" if abs(rho) >= 0.05 else "")
    print(f"  {label:50s} n={n:3d}  rho={rho:+.4f}{sig:2s} (p={p_rho:.3f})  "
          f"pearson={rp:+.4f} (p={p_rp:.3f})  t~{t:+.2f}")


def run():
    print("=" * 78)
    print("FUNDAMENTALS (bellwether aggregate) — TIMING IC vs SPY next-month ret")
    print(f"  Period {START} to {END}")
    print(f"  Bellwether set: {BELLWETHERS}")
    print("=" * 78)

    spy_me, spy_mret = _load_spy()
    fwd = spy_mret.shift(-1)

    print("\n[Loading fundamentals for each bellwether...]")
    panel = _load_bellwether_daily()
    if panel.empty:
        print("  ! Empty panel. Exiting.")
        return
    print(f"  Panel shape: {panel.shape}, date range "
          f"{panel.index.min().date()} .. {panel.index.max().date()}")

    print(f"  Unique features: {sorted({c[1] for c in panel.columns})}")

    # Resample to month-end (value KNOWN as of month-end t)
    mon = panel.resample("ME").last()

    print("\n--- CROSS-SECTIONAL MEDIAN features ---")
    for feature in ["net_margin", "debt_to_equity", "roe", "rev_qoq",
                    "rev_yoy", "roa_operating", "current_ratio",
                    "debt_to_assets", "net_income", "revenue"]:
        s = _cross_sectional_median(mon, feature)
        if s.empty:
            continue
        # Level
        _score(s, fwd, f"median({feature}) level")
        # 3-month change
        _score(s.diff(3), fwd, f"Δ(3m) median({feature})")
        # 12-month change
        _score(s.diff(12), fwd, f"Δ(12m) median({feature})")

    print("\n--- CROSS-SECTIONAL DISPERSION features ---")
    # Spread between winners and losers can signal regime
    for feature in ["net_margin", "rev_qoq", "debt_to_equity"]:
        s = _cross_sectional_dispersion(mon, feature)
        if s.empty:
            continue
        _score(s, fwd, f"cross-std({feature}) level")
        _score(s.diff(3), fwd, f"Δ(3m) cross-std({feature})")


if __name__ == "__main__":
    run()
