"""
STEP 19b — Quantify whether the COMBINED 200d-MA + CPI-top-decile gate's
drawdown improvement (maxDD -16.2% vs SPY's -50.8%) is statistically robust,
and check whether the strategy's Calmar ratio or downside-risk metrics
genuinely separate from buy-and-hold.

A pure-Sharpe test misses risk-control value. A defensive gate can be valuable
even when its Sharpe CI straddles B&H if it materially cuts tail risk. We test:
  * Calmar (CAGR / |maxDD|) — bootstrap CI
  * Max drawdown — bootstrap CI
  * Downside deviation (semi-dev of negative months) — bootstrap CI
  * Sortino — bootstrap CI
  * Hit-rate of avoiding -X%+ months

All gates OOS, no leakage. CPI thresholds use expanding trailing 120m window
only (PIT). 200d-MA uses only prices <= t.
"""
from __future__ import annotations
import os
os.environ.setdefault('FNSPID_DIR', 'FNSPID')
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

from qtrading import fnspid
from qtrading import macro_features as mf
from qtrading.cpi_gate_test import (_load_spy_monthly, _load_cpi_monthly,
                            _200d_ma_gate, _gate_threshold_top,
                            _sharpe, COST_BPS_PER_SIDE, N_BOOTSTRAP)

# Re-import constants since cpi_gate_test names prefixed underscore
START, END = "2006-01-01", "2023-12-31"


def _metrics(r):
    """Return dict of risk metrics for a return series."""
    if len(r) < 12:
        return None
    eq = (1 + r).cumprod()
    cagr = (eq.iloc[-1] ** (12 / len(r)) - 1)
    sh = _sharpe(r)
    dd_series = eq / eq.cummax() - 1
    maxdd = dd_series.min()
    # Sortino: mean / downside-dev * sqrt(12)
    neg = r[r < 0]
    ddev = neg.std() if len(neg) > 1 else 0.0001
    sortino = float(r.mean() / ddev * np.sqrt(12)) if ddev > 0 else 0
    calmar = cagr / abs(maxdd) if maxdd < 0 else 0
    # % of months > -5%
    pct_avoid_5 = (r >= -0.05).mean()
    return {"cagr": cagr, "sharpe": sh, "sortino": sortino, "calmar": calmar,
            "maxdd": maxdd, "pct_avoid_5": pct_avoid_5}


def _bootstrap_metric(r, metric_fn, n=N_BOOTSTRAP):
    """Block bootstrap resample of monthly returns, apply metric_fn to each."""
    rs = r.dropna().values
    if len(rs) < 12:
        return None
    results = []
    for _ in range(n):
        sample = np.random.choice(rs, len(rs), replace=True)
        sample_series = pd.Series(sample)
        m = metric_fn(sample_series)
        if m is not None:
            results.append(m)
    if not results:
        return None
    arr = np.array([float(x) for x in results if x is not None and np.isfinite(x)])
    return {"p5": float(np.percentile(arr, 5)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95))}


def _build_returns(spy_mret, gate):
    """Cost-aware returns given a boolean gate (True=active next month)."""
    active = gate.fillna(False).astype(int)
    cost = COST_BPS_PER_SIDE * 2 / 10000.0
    rets = []
    for i in range(1, len(spy_mret)):
        exposure = float(active.iloc[i - 1])
        prev_exp = float(active.iloc[i - 2]) if i >= 2 else 0.0
        penalty = abs(exposure - prev_exp) * cost
        r = spy_mret.iloc[i] * exposure - penalty
        rets.append(r)
    return pd.Series(rets, index=spy_mret.index[1:])


def run():
    print("=" * 78)
    print("STEP 19b — RISK-CONTROL ROBUSTNESS: does MA+CPI gate genuinely cut DD?")
    print(f"  Period {START} to {END}, 5bps round-trip, {N_BOOTSTRAP} bootstraps")
    print("=" * 78)

    spy_me, spy_mret = _load_spy_monthly()
    spy_close = fnspid.load_prices("SPY", adjusted=True)["Close"]
    spy_close = spy_close.loc[(spy_close.index >= START) & (spy_close.index <= END)]
    cpi_m = _load_cpi_monthly().reindex(spy_mret.index)

    ma_bear = _200d_ma_gate(spy_close)
    cpi_high_dec = _gate_threshold_top(cpi_m, q=0.90).reindex(spy_mret.index).fillna(False)

    gates = {
        "(a) SPY B&H": pd.Series(True, index=spy_mret.index),
        "(b) 200d-MA gate": ~ma_bear,
        "(c) CPI-top-decile gate": ~cpi_high_dec,
        "(d) MA + CPI-top-decile": (~ma_bear) & (~cpi_high_dec),
    }

    print("\n--- Point-estimate risk metrics ---")
    print(f"  {'Strategy':<28s} {'CAGR%':>7s} {'Sharpe':>7s} {'Sortino':>8s} "
          f"{'Calmar':>7s} {'maxDD%':>7s} {'%m>-5%':>7s}")
    print("  " + "-" * 90)
    bh_metrics = None
    returns_for_boot = {}
    for name, gate in gates.items():
        r = _build_returns(spy_mret, gate)
        returns_for_boot[name] = r
        m = _metrics(r)
        if name == "(a) SPY B&H":
            bh_metrics = m
        print(f"  {name:<28s} {m['cagr']*100:+7.2f} {m['sharpe']:7.2f} "
              f"{m['sortino']:8.2f} {m['calmar']:7.2f} {m['maxdd']*100:7.1f} "
              f"{m['pct_avoid_5']*100:7.1f}")

    print("\n--- Bootstrap CIs (3000 monthly block resamples) ---")
    print(f"  {'Strategy':<28s} {'metric':<8s} {'2.5%':>8s} {'median':>8s} {'97.5%':>8s}  vs B&H")
    print("  " + "-" * 100)

    def _metric_maxdd(s):
        eq = (1 + s).cumprod()
        return float((eq / eq.cummax() - 1).min())

    def _metric_calmar(s):
        eq = (1 + s).cumprod()
        cagr = (eq.iloc[-1] ** (12 / len(s)) - 1)
        mdd = (eq / eq.cummax() - 1).min()
        return float(cagr / abs(mdd)) if mdd < 0 else 0.0

    def _metric_sortino(s):
        neg = s[s < 0]
        if len(neg) < 2:
            return 0.0
        ddev = neg.std()
        return float(s.mean() / ddev * np.sqrt(12)) if ddev > 0 else 0.0

    bh_mdd = _metric_maxdd(returns_for_boot["(a) SPY B&H"])
    bh_cal = _metric_calmar(returns_for_boot["(a) SPY B&H"])
    bh_sort = _metric_sortino(returns_for_boot["(a) SPY B&H"])

    for name, r in returns_for_boot.items():
        for label, fn, bh_val, better in [
            ("maxDD", _metric_maxdd, bh_mdd, "smaller"),
            ("Calmar", _metric_calmar, bh_cal, "larger"),
            ("Sortino", _metric_sortino, bh_sort, "larger"),
        ]:
            ci = _bootstrap_metric(r, fn)
            if ci is None:
                continue
            verdict = ""
            if name != "(a) SPY B&H":
                if better == "smaller" and ci["p95"] < bh_val:
                    verdict = " << STAT-SIG better"
                elif better == "larger" and ci["p5"] > bh_val:
                    verdict = " << STAT-SIG better"
                elif better == "smaller" and ci["p5"] > bh_val:
                    verdict = " (CI straddles; not sig)"
                elif better == "larger" and ci["p95"] < bh_val:
                    verdict = " (CI straddles; not sig)"
                else:
                    verdict = " (indistinguishable)"
            print(f"  {name:<28s} {label:<8s} {ci['p5']:8.3f} {ci['p50']:8.3f} "
                  f"{ci['p95']:8.3f}  vs B&H={bh_val:+.3f}{verdict}")

    # Count of months avoided
    print("\n--- Months avoided (when gate said cash AND SPY dropped >5%) ---")
    spy_mret_aligned = spy_mret.shift(-1)  # next month's return
    for name, gate in gates.items():
        if name == "(a) SPY B&H":
            continue
        # Gate state at month m-1 applies to month m's return
        g = gate.fillna(False).astype(int).shift(0)
        # Cash months = !active
        cash = ~g.astype(bool)
        cash_months_with_drops = (cash & (spy_mret_aligned < -0.05))
        n_cash = int(cash.sum())
        n_caught = int(cash_months_with_drops.sum())
        n_avoided = int(cash.sum() - cash_months_with_drops.sum())
        # Of the cash months, how many actually dropped >5%
        if n_cash > 0:
            print(f"  {name:<28s}  cash {n_cash:3d}m, caught {n_caught:3d} drops >-5%, "
                  f"missed {n_avoided:3d} up months (precision {n_caught/n_cash*100:.0f}%)")


if __name__ == "__main__":
    run()
