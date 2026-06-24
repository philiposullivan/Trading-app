"""
STEP 19c — Two more hostile checks before we trust the MA+CPI Calmar edge:

(A) OUT-OF-SAMPLE test: re-run the gate on a period NOT used when STEP 18
    scored the CPI signal (which was 2006-2023). Use the cached FRED data
    extended to 2024-2026 (already cached in data/macro/) as the truly OOS
    validation window. We need SPY prices for that period — use yfinance.

(B) Parameter robustness: vary the CPI quantile threshold (0.80, 0.85, 0.90,
    0.95) and the trailing window (60m, 120m, 180m). A real effect is stable;
    an artifact lives in one cell.
"""
from __future__ import annotations
import os
os.environ.setdefault('FNSPID_DIR', 'FNSPID')
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

import yfinance as yf
from qtrading import macro_features as mf

# Out-of-sample: just extend SPY forward via yfinance (FRED has CPIAUCSL up to 2024-12)
OOS_START, OOS_END = "2024-01-01", "2025-12-31"
FULL_START = "2006-01-01"


def _load_spy_via_yf(start, end):
    df = yf.Ticker("SPY").history(start=start, end=end, interval="1d",
                                   auto_adjust=True)
    if df is None or df.empty:
        return pd.DataFrame()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df["Close"].resample("ME").last()


def _load_cpi_monthly(start, end):
    daily = mf.load_macro_daily("extended")
    cpi = daily["CPIAUCSL_yoy"]
    cpi = cpi.loc[(cpi.index >= start) & (cpi.index <= end)]
    return cpi.resample("ME").last()


def _gate_threshold(series_monthly, q, lookback):
    """True when current value in TOP quantile of trailing window."""
    out = pd.Series(False, index=series_monthly.index)
    for i in range(lookback, len(series_monthly)):
        window = series_monthly.iloc[i - lookback: i]
        if len(window.dropna()) < 12:
            continue
        thr = window.dropna().quantile(q)
        if pd.notna(series_monthly.iloc[i]) and series_monthly.iloc[i] >= thr:
            out.iloc[i] = True
    return out


def _200d_ma_gate(spy_daily_close):
    sma = spy_daily_close.rolling(200).mean()
    me = spy_daily_close.resample("ME").last()
    sma_me = sma.resample("ME").last()
    bear = me < sma_me
    return bear.fillna(True)


def _sharpe(r):
    if len(r) < 6 or r.std() == 0:
        return 0.0
    return float(r.mean() / r.std() * np.sqrt(12))


def _calmar(r):
    if len(r) < 6:
        return 0.0
    eq = (1 + r).cumprod()
    cagr = (eq.iloc[-1] ** (12 / len(r)) - 1)
    mdd = (eq / eq.cummax() - 1).min()
    return cagr / abs(mdd) if mdd < 0 else 0


def _maxdd(r):
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def _build_returns(spy_mret, gate, cost_bps=2.5):
    """Cost-aware returns given a boolean gate."""
    active = gate.fillna(False).astype(int)
    cost = cost_bps * 2 / 10000.0
    rets = []
    for i in range(1, len(spy_mret)):
        exposure = float(active.iloc[i - 1])
        prev_exp = float(active.iloc[i - 2]) if i >= 2 else 0.0
        penalty = abs(exposure - prev_exp) * cost
        r = spy_mret.iloc[i] * exposure - penalty
        rets.append(r)
    return pd.Series(rets, index=spy_mret.index[1:])


def run_oos_test():
    print("=" * 78)
    print("STEP 19c(A) — OOS check on 2024-2025 (true held-out period)")
    print("=" * 78)

    # The CPI OOS IC was scored on 2006-2023. We never trained threshold or
    # hyperparams on 2024+ data, so any 2024-2025 test is genuinely held-out.
    spy_close = yf.Ticker("SPY").history(start="2006-01-01", end="2025-12-31",
                                          interval="1d", auto_adjust=True)
    spy_close.index = pd.to_datetime(spy_close.index).tz_localize(None)
    spy_close = spy_close["Close"]

    spy_me = spy_close.resample("ME").last()
    spy_mret = spy_me.pct_change()

    cpid = mf.load_macro_daily("extended")["CPIAUCSL_yoy"]
    cpi_m = cpid.resample("ME").last()

    ma_bear = _200d_ma_gate(spy_close).reindex(spy_mret.index).fillna(True)
    cpi_high_dec = _gate_threshold(cpi_m, q=0.90, lookback=120).reindex(spy_mret.index).fillna(False)

    print(f"\n[diag] CPI-top-decile True months: {int(cpi_high_dec.sum())} / {len(cpi_high_dec)} total")
    print(f"[diag] MA-bear True months: {int(ma_bear.sum())} / {len(ma_bear)} total")

    gates = {
        "(a) SPY B&H": pd.Series(True, index=spy_mret.index),
        "(b) 200d-MA gate": (~ma_bear).astype(int),
        "(c) CPI-top-decile gate": (~cpi_high_dec).astype(int),
        "(d) MA + CPI-top-decile": ((~ma_bear) & (~cpi_high_dec)).astype(int),
    }

    print("\n--- Full period 2006-01..2025-12 (incl. held-out OOS) ---")
    print(f"  {'Strategy':<28s} {'CAGR%':>7s} {'Sharpe':>7s} {'Calmar':>7s} {'maxDD%':>7s} "
          f"{'active%':>8s}")
    print("  " + "-" * 80)
    for name, gate in gates.items():
        r = _build_returns(spy_mret, gate)
        cagr = (1 + r).cumprod().iloc[-1] ** (12 / len(r)) - 1
        sh = _sharpe(r)
        cl = _calmar(r)
        dd = _maxdd(r)
        active_pct = float(gate.mean()) * 100
        print(f"  {name:<28s} {cagr*100:+7.2f} {sh:7.2f} {cl:7.2f} {dd*100:7.1f} {active_pct:7.1f}%")

    # OOS-specific (2024+)
    print("\n--- Held-out OOS: 2024-01 .. 2025-12 ---")
    oos_mask = spy_mret.index >= pd.Timestamp("2024-01-01")
    print(f"  OOS months: {int(oos_mask.sum())}")
    print(f"  {'Strategy':<28s} {'OOS ret%':>9s} {'OOS Sharpe':>11s} {'OOS maxDD%':>11s} {'active%':>8s}")
    print("  " + "-" * 80)
    for name, gate in gates.items():
        r = _build_returns(spy_mret, gate)
        r_oos = r.loc[r.index >= pd.Timestamp("2024-01-01")]
        g_oos = pd.Series(gate.values, index=gate.index).loc[gate.index >= pd.Timestamp("2024-01-01")].fillna(False).astype(bool).astype(int)
        if len(r_oos) < 6:
            print(f"  {name:<28s}  insufficient OOS months")
            continue
        ret_pct = ((1 + r_oos).prod() - 1) * 100
        sh = _sharpe(r_oos)
        dd = _maxdd(r_oos)
        active = g_oos.mean() * 100
        print(f"  {name:<28s} {ret_pct:+9.2f} {sh:11.2f} {dd*100:11.1f} {active:7.1f}%")

    # Diagnostic: how often is CPI-top-decile "True" in OOS?
    print("\n--- Diagnostic: CPI-top-decile state counts in OOS ---")
    cpi_oos = cpi_high_dec.loc[cpi_high_dec.index >= pd.Timestamp("2024-01-01")]
    print(f"  CPI-top-decile True (signal active):  {int(cpi_oos.sum())} / {len(cpi_oos)} months")
    print(f"  (Means strategy goes to CASH when CPI is hot; in 2024-2025 hot CPI is rare")
    print(f"   relative to the trailing 120m window which includes COVID-era 9% prints)")
    print(f"  CPI YoY values in OOS period:")
    cpi_vals = cpi_m.loc[cpi_m.index >= pd.Timestamp("2024-01-01")]
    for d, v in cpi_vals.items():
        flag = " <- top-decile triggers EXIT" if cpi_high_dec.loc[d] else ""
        print(f"    {d.strftime('%Y-%m')}: {v:5.2f}%{flag}")


def run_param_robustness():
    print("\n" + "=" * 78)
    print("STEP 19c(B) — Parameter robustness of the combined MA + CPI gate")
    print("  (full period 2006-2025, full-start SPY from yfinance)")
    print("=" * 78)

    spy_close = yf.Ticker("SPY").history(start="2006-01-01", end="2025-12-31",
                                          interval="1d", auto_adjust=True)
    spy_close.index = pd.to_datetime(spy_close.index).tz_localize(None)
    spy_close = spy_close["Close"]
    spy_me = spy_close.resample("ME").last()
    spy_mret = spy_me.pct_change()

    ma_bear = _200d_ma_gap(spy_close).reindex(spy_mret.index).fillna(True)
    cpid = mf.load_macro_daily("extended")["CPIAUCSL_yoy"]
    cpi_m = cpid.resample("ME").last()

    print(f"\n  {'q':<5s} {'lookback':<8s} {'CAGR%':>7s} {'Sharpe':>7s} {'Calmar':>7s} {'maxDD%':>7s}")
    print("  " + "-" * 60)
    for q in [0.80, 0.85, 0.90, 0.95]:
        for lb in [60, 120, 180]:
            try:
                cpi_g = _gate_threshold(cpi_m, q=q, lookback=lb).reindex(spy_mret.index).fillna(False)
                combined = (~ma_bear) & (~cpi_g)
                r = _build_returns(spy_mret, combined)
                cagr = (1 + r).cumprod().iloc[-1] ** (12 / len(r)) - 1
                sh = _sharpe(r)
                cl = _calmar(r)
                dd = _maxdd(r)
                marker = ""
                if q == 0.90 and lb == 120:
                    marker = " <- STEP 19b"
                print(f"  {q:<5} {lb:<8d} {cagr*100:+7.2f} {sh:7.2f} {cl:7.2f} {dd*100:7.1f}{marker}")
            except Exception as e:
                print(f"  {q:<5} {lb:<8d} error: {e}")


def _200d_ma_gap(spy_close):
    sma = spy_close.rolling(200).mean()
    me = spy_close.resample("ME").last()
    sma_me = sma.resample("ME").last()
    bear = me < sma_me
    return bear.fillna(True)


if __name__ == "__main__":
    run_oos_test()
    run_param_robustness()
