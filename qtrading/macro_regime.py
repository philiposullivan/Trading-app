"""
Macro-regime conditioning layer on sector momentum.

Rate regime from TLT (long-Treasury ETF): TLT falling = long yields rising =
steepening/risk-on, which favours Financials and cyclicals over rate-proxy
defensives; TLT rising = yields falling = favours Utilities/Staples/Health.
Dollar regime from UUP: strong USD hurts Materials/Energy, helps Financials and
domestic consumer.

We turn the regime into a per-sector macro-favourability score, measure its IC,
check whether momentum's IC differs by regime, and test whether momentum+macro
improves the strategy and its drawdown versus pure momentum.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrading import fnspid
from qtrading import innov2

START, END = "2008-01-01", "2023-12-31"

RATES_UP = {"XLF": 1, "XLI": 1, "XLE": 0.5, "XLU": -1, "XLP": -0.5, "XLV": -0.5}
RATES_DN = {"XLU": 1, "XLP": 1, "XLV": 0.5, "XLF": -1}
USD_STRONG = {"XLF": 0.5, "XLY": 0.5, "XLB": -1, "XLE": -0.5}
USD_WEAK = {"XLB": 1, "XLE": 0.5, "XLF": -0.5}


def _mon(t):
    d = fnspid.load_prices(t, adjusted=True)
    if d.empty:
        return pd.Series(dtype=float)
    return d.loc[(d.index >= START) & (d.index <= END), "Close"].resample("ME").last()


def macro_panel(cols, index):
    tlt, uup = _mon("TLT"), _mon("UUP")
    rates_up = (tlt.pct_change(3) < 0).reindex(index).fillna(False)
    usd_strong = (uup.pct_change(3) > 0).reindex(index).fillna(False)
    score = pd.DataFrame(0.0, index=index, columns=cols)
    for m in index:
        for s, w in (RATES_UP if rates_up[m] else RATES_DN).items():
            if s in cols:
                score.loc[m, s] += w
        for s, w in (USD_STRONG if usd_strong[m] else USD_WEAK).items():
            if s in cols:
                score.loc[m, s] += w
    return score, rates_up, usd_strong


def _ic_subset(signal, fwd, months):
    from scipy.stats import spearmanr
    ics = []
    for m in months:
        if m not in signal.index or m not in fwd.index:
            continue
        s = signal.loc[m].dropna()
        f = fwd.loc[m].reindex(s.index).dropna()
        if len(f) < 5:
            continue
        ic, _ = spearmanr(s.reindex(f.index), f)
        if np.isfinite(ic):
            ics.append(ic)
    if len(ics) < 12:
        return None, 0
    return np.mean(ics), len(ics)


def run():
    innov2.START, innov2.END = START, END
    me, mret = innov2._etf_monthly()
    fwd = mret.shift(-1)
    cols = list(me.columns)
    mom = me.shift(1) / me.shift(12) - 1

    score, rates_up, usd_strong = macro_panel(cols, me.index)

    print("=== MACRO REGIME LAYER (2008-2023) ===")
    print(f"months rates-rising {int(rates_up.sum())}, rates-falling {int((~rates_up).sum())}; "
          f"USD-strong {int(usd_strong.sum())}, USD-weak {int((~usd_strong).sum())}")
    innov2._ic(mom, fwd, "momentum 12-1")
    innov2._ic(score, fwd, "macro tilt score")

    # does momentum work differently by regime?
    up_m = me.index[rates_up.reindex(me.index).fillna(False)]
    dn_m = me.index[~rates_up.reindex(me.index).fillna(False)]
    ic_up, n_up = _ic_subset(mom, fwd, up_m)
    ic_dn, n_dn = _ic_subset(mom, fwd, dn_m)
    print(f"  momentum IC | rates-rising {ic_up:+.3f} (n={n_up})  "
          f"rates-falling {ic_dn:+.3f} (n={n_dn})")

    # composite: momentum + macro tilt
    def z(d):
        return d.sub(d.mean(axis=1), axis=0).div(d.std(axis=1).replace(0, np.nan), axis=0)

    for w in (0.3, 0.5, 1.0):
        comp = z(mom) + w * z(score)
        innov2._ic(comp, fwd, f"momentum + {w}*macro")

    print("\n=== STRATEGY (top-3, crash filter, adjusted, cost 3bps) ===")
    innov2._strategy(me, mret, mom, "baseline momentum")
    innov2._strategy(me, mret, z(mom) + 0.5 * z(score), "momentum + 0.5 macro")
    innov2._strategy(me, mret, z(mom) + 1.0 * z(score), "momentum + 1.0 macro")
    innov2._strategy(me, mret, score, "macro tilt alone")


if __name__ == "__main__":
    run()
