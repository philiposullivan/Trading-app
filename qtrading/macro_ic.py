"""
Score the FRED macro features as TIME-SERIES predictors of next-month SPY return.

The macro features are economic aggregates (single-series per timestamp), so
they are NOT cross-sectional IC opportunities in the ic_battery sense. Instead
we treat each macro feature as a univariate timing signal for SPY:
  - For each feature x and each month t, take the value x_t known as of t
    (causally forward-filled).
  - Compute the Spearman rank correlation between x_t (level) and
    r_{t+1} (next month SPY return) over 2006-2023.
  - Also test YoY changes of x (delta_x over rolling window) since the LEVEL of
    rates captures regime only weakly; the CHANGE captures pivot moments.
  - We also evaluate T10Y2Y (yield curve slope) and y/y change CORSPECTIONS.

Bar: IC > +0.08 considered real. We follow the NEXT_STEPS guardrail:
"score every new signal's IC ... before trusting any backtest."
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
from qtrading import macro_features as mf

START, END = "2006-01-01", "2023-12-31"


def _spy_monthly():
    spy = fnspid.load_prices("SPY", adjusted=True)
    spc = spy.loc[(spy.index >= START) & (spy.index <= END), "Close"]
    me = spc.resample("ME").last()
    return me, me.pct_change()


def _score_univariate(feature_monthly: pd.Series, fwd_monthly: pd.Series,
                      label: str, min_obs=24):
    """Time-series Spearman (rank) and Pearson (level) correlation between a
    feature at month t and SPY return at month t+1.
    """
    df = pd.concat([feature_monthly.rename("x"),
                    fwd_monthly.rename("y")], axis=1).dropna()
    n = len(df)
    if n < min_obs:
        print(f"  {label:30s} n={n:3d}  (insufficient)")
        return
    rho, p_rho = spearmanr(df["x"], df["y"])
    rp,   p_rp = pearsonr(df["x"], df["y"])
    # Shrunk-to-zero IR: mean IC / std(IC) * sqrt(N-1) per-month bootstrap
    # (single time series, just use rho/sqrt(N-1) as t-stat)
    t = rho * np.sqrt(n - 1)
    sig = "**" if abs(rho) >= 0.08 else ("*" if abs(rho) >= 0.05 else "")
    print(f"  {label:30s} n={n:3d}  rho={rho:+.4f}{sig:2s} (p={p_rho:.3f})  "
          f"pearson={rp:+.4f} (p={p_rp:.3f})  t~{t:+.2f}")


def run():
    print("=" * 70)
    print("MACRO FEATURE — UNIVARIATE TIMING IC vs SPY next-month return")
    print(f"  Period {START} to {END}")
    print("=" * 70)

    spy_me, spy_mret = _spy_monthly()
    fwd = spy_mret.shift(-1)

    # Load daily macro, resample to month-end (the value KNOWN at month-end t).
    # Because macro_features already applies the release lag before ffill,
    # the value at month-end t only reflects macro observations public as of t.
    daily = mf.load_macro_daily("extended")
    mon = daily.resample("ME").last()

    print("\n--- LEVEL features (macro value at month t -> SPY return at t+1) ---")
    for col in mon.columns:
        _score_univariate(mon[col], fwd, f"{col} (level)")

    # Add YoY changes for daily/yield series where levels trend
    print("\n--- DELTA features (1-month change in macro -> SPY return at t+1) ---")
    for col in mon.columns:
        diff = mon[col].diff()
        _score_univariate(diff, fwd, f"d(1m) {col}")

    # 12-month changes for slower-moving series (CPI, debt/GDP, GDP)
    print("\n--- 12-MONTH DELTA features (slower-moving macro) ---")
    for col in ["CPIAUCSL_yoy", "GFDEGDQ188S", "GDPC1_qoq", "A191RL1Q225SBEA_qoq"]:
        if col in mon.columns:
            diff12 = mon[col].diff(12)
            _score_univariate(diff12, fwd, f"d(12m) {col}")

    # Composite: yield curve slope (10y-2y) level AND change combined
    print("\n--- COMPOSITE timing signals ---")
    if "T10Y2Y" in mon.columns:
        # z-score of slope level + z-score of slope 6m change
        z_lvl = (mon["T10Y2Y"] - mon["T10Y2Y"].mean()) / mon["T10Y2Y"].std()
        diff6 = mon["T10Y2Y"].diff(6)
        z_chg = (diff6 - diff6.mean()) / diff6.std()
        composite = z_lvl + z_chg
        _score_univariate(composite, fwd, "T10Y2Y slope level + 6m change")

    if "DFF" in mon.columns and "DGS10" in mon.columns:
        # Term premium proxy
        tp = mon["DGS10"] - mon["DFF"]
        _score_univariate(tp, fwd, "10y - FedFunds (term premium)")
        diff_tp = tp.diff(3)
        _score_univariate(diff_tp, fwd, "d(3m) term premium")


if __name__ == "__main__":
    run()
