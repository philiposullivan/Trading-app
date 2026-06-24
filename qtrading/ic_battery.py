"""
Rapid IC battery: ~35 signal families across momentum, reversal, risk-adjusted,
overnight/intraday, volume, volatility structure, higher moments, 52-week-high,
efficiency, information-discreteness, relative strength, illiquidity. Each is
scored by cross-sectional information coefficient vs next-month sector return.
The goal is to map the IC ceiling empirically.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qtrading import fnspid

ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLC"]
START, END = "2006-01-01", "2023-12-31"


def _f(field, adj):
    out = {}
    for e in ETFS:
        d = fnspid.load_prices(e, adjusted=adj)
        if not d.empty:
            out[e] = d.loc[(d.index >= START) & (d.index <= END), field]
    return pd.DataFrame(out)


def _ic(sig, fwd):
    ics = []
    for m in sig.index.intersection(fwd.index):
        s = sig.loc[m].dropna()
        f = fwd.loc[m].reindex(s.index).dropna()
        if len(f) < 5:
            continue
        ic, _ = spearmanr(s.reindex(f.index), f)
        if np.isfinite(ic):
            ics.append(ic)
    if len(ics) < 24:
        return None, None, 0
    return np.mean(ics), np.mean(ics) / np.std(ics) * np.sqrt(len(ics)), len(ics)


def run():
    C = _f("Close", True); O = _f("Open", False); Cr = _f("Close", False)
    H = _f("High", True); L = _f("Low", True); V = _f("Volume", False)
    spy = fnspid.load_prices("SPY", adjusted=True)
    spc = spy.loc[(spy.index >= START) & (spy.index <= END), "Close"]
    dret = C.pct_change()
    me = C.resample("ME").last()
    mret = me.pct_change(); fwd = mret.shift(-1)
    M = lambda d: d.resample("ME").last()
    wk = C.resample("W-FRI").last().pct_change()
    on = O / Cr.shift(1) - 1
    intr = Cr / O - 1
    dv = C * V
    spm = spc.resample("ME").last()

    S = {}
    S["mom_12_1"] = me.shift(1) / me.shift(12) - 1
    S["mom_6_1"] = me.shift(1) / me.shift(6) - 1
    S["mom_3m"] = me / me.shift(3) - 1
    S["mom_12m"] = me / me.shift(12) - 1
    S["rev_1m"] = -(me / me.shift(1) - 1)
    S["rev_1w(mo)"] = -M(C / C.shift(5) - 1)
    S["tstat_26w"] = M(wk.rolling(26).mean() / wk.rolling(26).std())
    S["tstat_52w"] = M(wk.rolling(52).mean() / wk.rolling(52).std())
    S["retvol_6m"] = (me / me.shift(6) - 1) / M(dret.rolling(126).std())
    S["overnight_60d"] = M(on.rolling(60).sum())
    S["overnight_40d"] = M(on.rolling(40).sum())
    S["intraday_60d"] = M(intr.rolling(60).sum())
    S["lowvol_6m"] = -M(dret.rolling(126).std())
    S["vol_change"] = M(dret.rolling(21).std() - dret.rolling(63).std())
    S["skew_6m"] = M(dret.rolling(126).skew())
    S["kurt_6m"] = M(dret.rolling(126).kurt())
    S["MAX_1m"] = -M(dret.rolling(21).max())
    S["MIN_1m"] = M(dret.rolling(21).min())
    S["near_52w_high"] = me / M(C.rolling(252).max())
    S["dist_ma200"] = me / M(C.rolling(200).mean()) - 1
    eff = (C - C.shift(63)).abs() / dret.abs().rolling(63).sum().replace(0, np.nan) / C
    S["efficiency_3m"] = M(eff)
    S["accel_3m"] = (me / me.shift(3) - 1) - (me.shift(1) / me.shift(4) - 1)
    S["frog_in_pan"] = np.sign(me / me.shift(3) - 1) * M((dret > 0).rolling(63).mean())
    S["dvol_pickup"] = M(dv.rolling(21).mean() / dv.rolling(126).mean())
    S["vol_z"] = M((V - V.rolling(63).mean()) / V.rolling(63).std())
    obv = (np.sign(dret).fillna(0) * V).cumsum()
    S["obv_slope_3m"] = M(obv - obv.shift(63))
    S["downside_vol"] = -M(dret.clip(upper=0).rolling(126).std())
    S["updown_volratio"] = M(dret.clip(lower=0).rolling(126).std() / dret.clip(upper=0).rolling(126).std().replace(0, np.nan))
    S["term_mom"] = (me / me.shift(3) - 1) - (me / me.shift(12) - 1)
    S["range_3m"] = -M(((H - L) / C).rolling(63).mean())
    S["amihud_illiq"] = M((dret.abs() / dv.replace(0, np.nan)).rolling(63).mean())
    S["rel_strength_6m"] = (me / me.shift(6) - 1).sub((spm / spm.shift(6) - 1), axis=0)
    S["mom_of_mom"] = (me / me.shift(6) - 1) - (me.shift(3) / me.shift(9) - 1)
    S["volofvol"] = -M(dret.rolling(21).std().rolling(63).std())

    rows = []
    for name, sig in S.items():
        mic, ir, n = _ic(sig, fwd)
        if mic is not None:
            rows.append((name, mic, ir, n))
    rows.sort(key=lambda x: -abs(x[1]))
    print(f"{'signal':18s} {'meanIC':>7} {'IC-IR':>6} {'n':>4}")
    for name, mic, ir, n in rows:
        print(f"{name:18s} {mic:+7.3f} {ir:+6.2f} {n:>4}")
    best = max(abs(r[1]) for r in rows)
    print(f"\nmax |IC| across {len(rows)} signals: {best:.3f}")
    return rows


if __name__ == "__main__":
    run()
