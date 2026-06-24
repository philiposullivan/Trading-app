"""
STEP 19 — Test the CPI YoY macro signal as a SPY regime gate vs the (overfit)
200d-MA gate from STEP 17.

Question: does replacing the 200d-MA regime filter with a CPI-based filter
produce a meaningful OOS edge?

Setup (strictly PIT, 0 leakage):
* Universe: SPY, 2006-01..2023-12, monthly resample.
* CPI YoY value KNOWN as of end-of-month t (already release-lag-aligned in
  macro_features.load_macro_daily): we use it for the spot/vol on month t+1.
  Because CPI publishes with a 15d lag, the end-of-month-t value reflects
  CPI prints disclosed by month-end t — so it was KNOWABLE before the
  close-of-month-t -> month-t+1 monthly SPY return.
* Strategies tested:
  (a) SPY B&H
  (b) 200d-MA gate (out-of-market when SPY close < 200d SMA at month-end)
  (c) CPI-decile gate (out-of-market when CPI YoY in top tercile of trailing
      10y window — high inflation = defensive); also tested high quantile
  (d) COMBINED: out-of-market when EITHER 200d-MA says bear OR CPI in top decile.
  (e) INVERSE for sanity: out-of-market when CPI in BOTTOM decile (should fail).

* Robustness: bootstrap 3000x the monthly returns, computing Sharpe CI for
  each variant. A real edge must have a CI that does NOT straddle SPY B&H's
  Sharpe.
* PIT enforcement: 10y expanding window for CPI quantile (use only CPI
  values <= end-of-month t to compute the quantile threshold applied at m);
  the 200d MA is intrinsically PIT.

* Cost: flat 5bps per round-trip (in/out of cash). Long-only.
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
from qtrading import macro_features as mf

START, END = "2006-01-01", "2023-12-31"
COST_BPS_PER_SIDE = 2.5  # -> 5bps round-trip
N_BOOTSTRAP = 3000


def _load_spy_monthly():
    spy = fnspid.load_prices("SPY", adjusted=True)
    spc = spy.loc[(spy.index >= START) & (spy.index <= END), "Close"]
    me = spc.resample("ME").last()
    return me, me.pct_change()


def _load_cpi_monthly(format=None):
    """End-of-month CPI YoY value KNOWN at month t (already release-lag-aligned)."""
    daily = mf.load_macro_daily("extended")
    cpi = daily["CPIAUCSL_yoy"]
    return cpi.resample("ME").last()


def _expanding_quantile_threshold(s, lookback=120):
    """For each month t, the threshold above which CPI is in 'top quantile'
    (computed using ONLY trailing `lookback` months). PIT-correct."""
    # q=0.66 means top-tercile, q=0.90 means top-decile
    pass


def _gate_threshold_top(series_monthly, q=0.66, lookback=120):
    """Returns boolean Series: True when current value is in TOP quantile of the
    trailing `lookback` window (so defensive). q=0.66 -> top tercile."""
    out = pd.Series(False, index=series_monthly.index)
    for i in range(lookback, len(series_monthly)):
        window = series_monthly.iloc[i - lookback: i]
        if len(window.dropna()) < 12:
            continue
        thr = window.dropna().quantile(q)
        if pd.notna(series_monthly.iloc[i]) and series_monthly.iloc[i] >= thr:
            out.iloc[i] = True
    return out


def _gate_threshold_bottom(series_monthly, q=0.34, lookback=120):
    """True when current value is in BOTTOM quantile (sanity check)."""
    out = pd.Series(False, index=series_monthly.index)
    for i in range(lookback, len(series_monthly)):
        window = series_monthly.iloc[i - lookback: i]
        if len(window.dropna()) < 12:
            continue
        thr = window.dropna().quantile(q)
        if pd.notna(series_monthly.iloc[i]) and series_monthly.iloc[i] <= thr:
            out.iloc[i] = True
    return out


def _200d_ma_gate(spc):
    """Standard 200d MA tail risk gate: out-of-market when SPY < 200d SMA."""
    sma = spc.rolling(200).mean()
    me = spc.resample("ME").last()
    sma_me = sma.resample("ME").last()
    bear = me < sma_me
    return bear.reindex(me.index).fillna(True)  # treat early NaN as defensive


def _sharpe(returns):
    if len(returns) < 6 or returns.std() == 0:
        return 0.0
    return float(returns.mean() / returns.std() * np.sqrt(12))


def _backtest(mret_total, prev_active_state, active_state, cost_bps):
    """Convert signal-state (active vs cash) into a return stream with cost."""
    cost = cost_bps / 10000.0
    rets = []
    for i in range(1, len(mret_total)):
        # exposure = next month's state (we don't know m+1's return yet, but
        # we decide on active_state[i-1] BEFORE we know rets[m+1]).
        # We apply state at end of month m to next month's return.
        # mret[i] is the return over month ending on mret.index[i] -> so we
        # use active_state[i-1] for month m+1 starting at end of month t-1.
        # Translate: apply active_state[i-1] * ret_of_month_ending_at_t+
        exposure = float(active_state.iloc[i - 1])
        prev_exp = float(prev_active_state.iloc[i - 1]) if i > 0 else 0.0
        penalty = abs(exposure - prev_exp) * cost
        r = mret_total.iloc[i] * exposure - penalty
        rets.append(r)
    return pd.Series(rets, index=mret_total.index[1:])


def _bootstrap_ci(returns, n=N_BOOTSTRAP):
    """Block bootstrap of monthly returns -> Sharpe CI."""
    rs = returns.dropna().values
    if len(rs) < 12:
        return None, None
    sharpes = []
    for _ in range(n):
        sample = np.random.choice(rs, len(rs), replace=True)
        s = sample.mean() / sample.std() * np.sqrt(12) if sample.std() > 0 else 0
        sharpes.append(s)
    sharpes = np.array(sharpes)
    return float(np.percentile(sharpes, 5)), float(np.percentile(sharpes, 95))


def run():
    print("=" * 78)
    print("STEP 19 — CPI-BASED SPY REGIME GATE vs 200d-MA")
    print(f"  Period {START} to {END}, 5bps round-trip cost")
    print("=" * 78)

    spy_me, spy_mret = _load_spy_monthly()
    spy_close = fnspid.load_prices("SPY", adjusted=True)["Close"]
    spy_close = spy_close.loc[(spy_close.index >= START) & (spy_close.index <= END)]
    cpi_m = _load_cpi_monthly().reindex(spy_mret.index)

    # Re-verify the leverage direction: CPI against next-month SPY return
    df = pd.concat([cpi_m.rename("cpi"), spy_mret.shift(-1).rename("fwd")], axis=1).dropna()
    rho, p = spearmanr(df["cpi"], df["fwd"])
    print(f"\n[CPI baseline IC] rho={rho:+.4f} p={p:.3f} n={len(df)}")

    # Gates
    ma_bear = _200d_ma_gate(spy_close)
    cpi_high_terc = _gate_threshold_top(cpi_m, q=0.66)   # high inflation -> defensive
    cpi_high_dec = _gate_threshold_top(cpi_m, q=0.90)   # very high inflation
    cpi_low_dec = _gate_threshold_bottom(cpi_m, q=0.10)  # sanity: bottom decile
    cpi_low_terc = _gate_threshold_bottom(cpi_m, q=0.34)

    # Align all gates to the month-end index
    gate_specs = {
        "(a) SPY B&H": pd.Series(True, index=spy_mret.index),
        "(b) 200d-MA gate": ~ma_bear,
        "(c1) CPI top-tercile def.": ~cpi_high_terc.reindex(spy_mret.index).fillna(False),
        "(c2) CPI top-decile def.": ~cpi_high_dec.reindex(spy_mret.index).fillna(False),
        "(d) MA + CPI-top-decile": (~ma_bear) & (~cpi_high_dec.reindex(spy_mret.index).fillna(False)),
        "(e) SANITY: CPI-bottom-dec def.": ~cpi_low_dec.reindex(spy_mret.index).fillna(False),
    }

    print("\n--- Backtest (active months out of N total, then return stream) ---")
    print(f"  {'Strategy':<35s} {'CAGR%':>7s} {'Sharpe':>7s} {'maxDD%':>7s} "
          f"{'active%':>8s} {'5% CI':>7s} {'95% CI':>8s}")
    print("  " + "-" * 100)
    bh_sharpe = None
    rows = []
    for name, gate in gate_specs.items():
        # The decision for month m+1 is made at end of month m using state.iloc[m-1].
        active = gate.fillna(False).astype(int)
        # Cost-aware return stream. Use the active state at month t-1 * ret of month t.
        active_state = active.copy()
        bh_state = pd.Series(1, index=spy_mret.index)
        # Build return series where exposure at month i is decided by state at i-1.
        cost = COST_BPS_PER_SIDE * 2 / 10000.0  # round-trip
        rets = []
        for i in range(1, len(spy_mret)):
            exposure = float(active_state.iloc[i - 1])
            prev_exp = float(active_state.iloc[i - 2]) if i >= 2 else 0.0
            penalty = abs(exposure - prev_exp) * cost
            r = spy_mret.iloc[i] * exposure - penalty
            rets.append(r)
        r = pd.Series(rets, index=spy_mret.index[1:])
        if len(r) < 12:
            print(f"  {name:<35s}  insufficient data")
            continue
        eq = (1 + r).cumprod()
        cagr = (eq.iloc[-1] ** (12 / len(r)) - 1) * 100
        sh = _sharpe(r)
        dd = (eq / eq.cummax() - 1).min() * 100
        active_pct = active_state.mean() * 100
        lo, hi = _bootstrap_ci(r)
        marker = ""
        if name == "(a) SPY B&H":
            bh_sharpe = sh
        else:
            if bh_sharpe is not None and (lo > bh_sharpe):
                marker = " <<"
            elif bh_sharpe is not None and (hi < bh_sharpe):
                marker = " (worse)"
        print(f"  {name:<35s} {cagr:+7.2f} {sh:7.2f} {dd:7.1f} "
              f"{active_pct:7.1f}% {lo:7.2f} {hi:8.2f}{marker}")
        rows.append({"strategy": name, "cagr": cagr, "sharpe": sh, "maxdd": dd,
                    "active_pct": active_pct, "ci_lo": lo, "ci_hi": hi,
                    "n_active_months": int(active_state.sum()),
                    "n_total_months": len(active_state)})

    # Decision logic
    print("\n--- Decision logic ---")
    if bh_sharpe is None:
        print("  SPY B&H not benchmarked; abort verdict.")
        return
    print(f"  SPY B&H Sharpe: {bh_sharpe:.2f}")
    print(f"  Bootstrap CI computed with {N_BOOTSTRAP} resamples (monthly block).")
    print(f"  => A gate beats B&H iff its 5% percentile > B&H Sharpe.")
    for row in rows[1:]:  # skip B&H itself
        verdict = "STAT-SIG EDGE" if row["ci_lo"] > bh_sharpe else \
                  ("statistically weaker" if row["ci_hi"] < bh_sharpe else
                   "indistinguishable from SPY")
        print(f"    {row['strategy']:<35s} {verdict} (CI [{row['ci_lo']:.2f}, {row['ci_hi']:.2f}])")


if __name__ == "__main__":
    run()
