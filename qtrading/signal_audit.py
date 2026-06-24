"""
Rigorous signal-quality audit for the sector strategy. No leverage anywhere.

audit()      data-quality checks (missing, zeros, outliers, stale, dividend impact)
ic_sweep()   information coefficient of many momentum specs (the clean measure of
             signal quality: rank-correlation of signal vs NEXT-month return)
strat(spec)  monthly sector dual-momentum for a given spec, reports Sharpe etc.
compare()    before/after: unadjusted vs adjusted prices, old spec vs best spec
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qtrading import fnspid

ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]


def _monthly(adjusted=True, start="2005-01-01", end="2023-12-31"):
    cols = {}
    for t in ETFS:
        d = fnspid.load_prices(t, adjusted=adjusted)
        if not d.empty:
            cols[t] = d.loc[(d.index >= start) & (d.index <= end), "Close"]
    px = pd.DataFrame(cols).sort_index()
    me = px.resample("ME").last()
    return me, me.pct_change()


def audit():
    print("=== DATA-QUALITY AUDIT (sector ETFs + SPY) ===")
    print(f"{'tkr':5s} {'rows':>5} {'NaN':>4} {'<=0':>4} {'maxDay%':>8} "
          f"{'stale':>5} {'div-impact':>10}")
    for t in ETFS + ["SPY"]:
        raw = fnspid.load_prices(t, adjusted=False)
        adj = fnspid.load_prices(t, adjusted=True)
        if raw.empty:
            print(f"{t:5s} MISSING")
            continue
        dr = raw["Close"].pct_change()
        stale = int((raw["Close"].diff() == 0).sum())
        nan = int(raw.isna().sum().sum())
        zero = int((raw["Close"] <= 0).sum())
        maxd = float(dr.abs().max() * 100)
        price_ret = raw["Close"].iloc[-1] / raw["Close"].iloc[0]
        tot_ret = adj["Close"].iloc[-1] / adj["Close"].iloc[0]
        div = (tot_ret / price_ret - 1) * 100  # cumulative dividend uplift
        print(f"{t:5s} {len(raw):>5} {nan:>4} {zero:>4} {maxd:>7.1f}% "
              f"{stale:>5} {div:>9.1f}%")
    print("'div-impact' is how much total return exceeds price-only return over "
          "the sample. Non-trivial values confirm the unadjusted-price bug mattered.")


def _signal(me, mret, lb, skip, method):
    if method == "raw":
        return me.shift(skip) / me.shift(lb) - 1
    if method == "riskadj":
        ret = me.shift(skip) / me.shift(lb) - 1
        vol = mret.rolling(lb).std()
        return ret / vol.replace(0, np.nan)
    if method == "consistency":
        pos = (mret > 0).astype(float)
        return pos.shift(skip).rolling(lb - skip if lb > skip else lb).mean()
    raise ValueError(method)


def ic_sweep(adjusted=True):
    me, mret = _monthly(adjusted=adjusted)
    fwd = mret.shift(-1)  # next-month sector return (no lookahead)
    print(f"\n=== INFORMATION COEFFICIENT SWEEP (adjusted={adjusted}) ===")
    print(f"{'spec':28s} {'meanIC':>7} {'IC-IR':>6} {'months':>7}")
    results = []
    for method in ("raw", "riskadj", "consistency"):
        for lb in (1, 3, 6, 12):
            for skip in (0, 1):
                if skip >= lb:
                    continue
                sig = _signal(me, mret, lb, skip, method)
                ics = []
                for m in sig.index:
                    s = sig.loc[m].dropna()
                    f = fwd.loc[m].reindex(s.index).dropna() if m in fwd.index else None
                    if f is None or len(f) < 5:
                        continue
                    s2 = s.reindex(f.index)
                    ic, _ = spearmanr(s2, f)
                    if np.isfinite(ic):
                        ics.append(ic)
                if len(ics) > 24:
                    mic = np.mean(ics)
                    ir = mic / np.std(ics) * np.sqrt(len(ics)) if np.std(ics) > 0 else 0
                    name = f"{method}_lb{lb}m_skip{skip}"
                    results.append((name, mic, ir, len(ics)))
    for name, mic, ir, n in sorted(results, key=lambda x: -x[2]):
        print(f"{name:28s} {mic:+7.3f} {ir:+6.2f} {n:>7}")
    return results


def strat(lb=6, skip=1, method="raw", top=3, adjusted=True, crash=True,
          cost_bps=3, start="2005-01-01", end="2023-12-31"):
    me, mret = _monthly(adjusted=adjusted, start=start, end=end)
    sig = _signal(me, mret, lb, skip, method)
    spy = fnspid.load_prices("SPY", adjusted=adjusted)
    spy_m = spy.loc[(spy.index >= start) & (spy.index <= end), "Close"].resample("ME").last()
    spy_ma = spy.loc[(spy.index >= start) & (spy.index <= end), "Close"].rolling(200).mean().resample("ME").last()
    spy_r = spy_m.pct_change()
    c = cost_bps / 10000.0
    rr, prev = [], set()
    for i in range(1, len(me)):
        s = sig.iloc[i - 1].dropna()
        if crash and pd.notna(spy_ma.iloc[i - 1]) and spy_m.iloc[i - 1] < spy_ma.iloc[i - 1]:
            picks = []
        else:
            s = s[s > 0] if method != "consistency" else s[s > 0.5]
            picks = list(s.sort_values(ascending=False).head(top).index)
        ret = mret.iloc[i][picks].mean() * (len(picks) / top) if picks else 0.0
        ret -= len(set(picks) ^ prev) / max(top, 1) * c
        prev = set(picks)
        rr.append(ret)
    r = pd.Series(rr)
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (12 / len(r)) - 1
    sharpe = (r.mean() * 12) / (r.std() * np.sqrt(12)) if r.std() > 0 else 0
    dd = (eq / eq.cummax() - 1).min()
    return dict(cagr=cagr * 100, sharpe=sharpe, maxdd=dd * 100, final=eq.iloc[-1])


def _p(label, m):
    print(f"{label:42s} CAGR {m['cagr']:+6.1f}%  Sharpe {m['sharpe']:4.2f}  "
          f"maxDD {m['maxdd']:6.1f}%")


def compare():
    print("\n=== BEFORE / AFTER ===")
    _p("OLD: unadjusted, 6mo raw mom", strat(lb=6, skip=0, method="raw", adjusted=False))
    _p("FIX1: adjusted prices, same spec", strat(lb=6, skip=0, method="raw", adjusted=True))
    _p("FIX2: adjusted + 12-1 raw mom", strat(lb=12, skip=1, method="raw", adjusted=True))
    _p("FIX3: adjusted + 12-1 risk-adj", strat(lb=12, skip=1, method="riskadj", adjusted=True))
    _p("SPY buy & hold (adjusted)", _spy_bh())


def _spy_bh(start="2005-01-01", end="2023-12-31"):
    spy = fnspid.load_prices("SPY", adjusted=True)
    c = spy.loc[(spy.index >= start) & (spy.index <= end), "Close"]
    r = c.resample("ME").last().pct_change().dropna()
    eq = (1 + r).cumprod()
    return dict(cagr=(eq.iloc[-1] ** (12 / len(r)) - 1) * 100,
                sharpe=(r.mean() * 12) / (r.std() * np.sqrt(12)),
                maxdd=(eq / eq.cummax() - 1).min() * 100, final=eq.iloc[-1])
