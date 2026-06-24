"""
Innovation loops: overnight/intraday decomposition, signal coherence, lead-lag.
Each reports information coefficient and, where relevant, a strategy comparison
against baseline price momentum. Reuses innov2 helpers for IC and strategy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qtrading import fnspid
from qtrading import innov2

ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLC"]
START, END = "2006-01-01", "2023-12-31"


def _frame(field, adjusted):
    out = {}
    for e in ETFS:
        d = fnspid.load_prices(e, adjusted=adjusted)
        if d.empty:
            continue
        d = d.loc[(d.index >= START) & (d.index <= END)]
        out[e] = d[field]
    return pd.DataFrame(out)


def _setup():
    innov2.START, innov2.END = START, END


# ---- Loop 1: overnight vs intraday -----------------------------------------
def overnight_intraday():
    _setup()
    O = _frame("Open", adjusted=False)
    C = _frame("Close", adjusted=False)
    on = O / C.shift(1) - 1     # overnight (close->open)
    intr = C / O - 1            # intraday (open->close)
    print("=== LOOP 1: overnight vs intraday ===")
    print("cumulative return decomposition per sector:")
    for e in ETFS:
        if e in on:
            co = (1 + on[e].dropna()).prod() - 1
            ci = (1 + intr[e].dropna()).prod() - 1
            print(f"  {e}: overnight {co*100:+7.0f}%   intraday {ci*100:+7.0f}%")

    Cadj = _frame("Close", adjusted=True)
    me = Cadj.resample("ME").last()
    mret = me.pct_change()
    fwd = mret.shift(-1)
    on_sig = on.rolling(60).sum().resample("ME").last()
    intr_sig = intr.rolling(20).sum().resample("ME").last()
    mom = me.shift(1) / me.shift(12) - 1
    print("\nIC vs next-month return:")
    innov2._ic(mom, fwd, "price momentum 12-1")
    innov2._ic(on_sig, fwd, "overnight-mom 60d")
    innov2._ic(-intr_sig, fwd, "intraday-reversal 20d")

    def z(d):
        return d.sub(d.mean(1), axis=0).div(d.std(1).replace(0, np.nan), axis=0)

    print("\nstrategy:")
    innov2._strategy(me, mret, mom, "price momentum")
    innov2._strategy(me, mret, on_sig, "overnight-mom rotation")
    innov2._strategy(me, mret, z(mom) + z(on_sig), "momentum + overnight")


# ---- Loop 2: signal coherence ----------------------------------------------
def coherence():
    _setup()
    Cadj = _frame("Close", adjusted=True)
    wk = Cadj.resample("W-FRI").last()
    wret = wk.pct_change()
    me = Cadj.resample("ME").last()
    mret = me.pct_change()
    fwd = mret.shift(-1)

    fracpos = (wret > 0).rolling(26).mean().resample("ME").last()
    tstat = (wret.rolling(26).mean() / wret.rolling(26).std() * np.sqrt(26)).resample("ME").last()
    mom = me.shift(1) / me.shift(12) - 1
    print("=== LOOP 2: signal coherence ===\nIC vs next-month return:")
    innov2._ic(mom, fwd, "price momentum 12-1")
    innov2._ic(fracpos, fwd, "coherence frac-pos 26w")
    innov2._ic(tstat, fwd, "trend t-stat 26w")

    def z(d):
        return d.sub(d.mean(1), axis=0).div(d.std(1).replace(0, np.nan), axis=0)

    print("\nstrategy:")
    innov2._strategy(me, mret, mom, "price momentum")
    innov2._strategy(me, mret, tstat, "trend t-stat rotation")
    innov2._strategy(me, mret, z(mom) + z(tstat), "momentum x coherence")
    # coherence-FILTER: momentum, but only keep coherent ones
    filt = mom.where(fracpos > 0.55)
    innov2._strategy(me, mret, filt, "momentum filtered by coherence>0.55")


# ---- Loop 3: cross-sector lead-lag -----------------------------------------
def leadlag(train_end="2014-12-31"):
    _setup()
    Cadj = _frame("Close", adjusted=True)
    wk = Cadj.resample("W-FRI").last().pct_change().dropna()
    cols = list(wk.columns)
    tr = wk.loc[wk.index <= train_end]
    # for each sector j, find the leader i maximising corr(i[t-1], j[t]) on train
    leaders = {}
    print("=== LOOP 3: cross-sector lead-lag (leaders learned on train 2006-2014) ===")
    for j in cols:
        best, bestc = None, 0
        for i in cols:
            if i == j:
                continue
            c = tr[i].shift(1).corr(tr[j])
            if abs(c) > abs(bestc):
                best, bestc = i, c
        leaders[j] = (best, bestc)
    for j, (i, c) in leaders.items():
        print(f"  {j} <- {i}  (lag-1 corr {c:+.2f})")

    # OOS signal: each sector's score = leader's last-week return (sign by corr)
    me = Cadj.resample("ME").last()
    mret = me.pct_change()
    fwd = mret.shift(-1)
    sig_w = pd.DataFrame(index=wk.index, columns=cols, dtype=float)
    for j, (i, c) in leaders.items():
        sig_w[j] = np.sign(c) * wk[i].shift(1)
    sig_m = sig_w.resample("ME").last()
    test = sig_m.index > train_end
    print("\nIC vs next-month return (OOS 2015-2023):")
    innov2._ic(sig_m.loc[test], fwd.loc[fwd.index > train_end], "lead-lag predictor")
    mom = me.shift(1) / me.shift(12) - 1
    innov2._ic(mom.loc[mom.index > train_end], fwd.loc[fwd.index > train_end], "price momentum (same window)")
