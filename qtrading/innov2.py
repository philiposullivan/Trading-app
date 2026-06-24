"""
Non-obvious signal battery round 2, with information coefficient on each, then a
composite. IC = monthly cross-sectional Spearman correlation of the signal vs the
NEXT month's sector return across the 11 SPDR sectors (clean, no lookahead).

Signals:
  breadth      % of a sector's constituent stocks above their 200d/50d MA
  compression  low realised vol now (coiled spring) -> tests direction AND magnitude
  crowding     momentum extremity -> tests whether crowded momentum reverses
  momentum     12-1 trailing return (baseline, for reference + composite)
Composite stacks the signals that show real IC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qtrading import fnspid

CONSTITUENTS = {
    "XLK": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "ADBE", "CSCO", "INTC", "AMD", "QCOM", "TXN", "IBM"],
    "XLC": ["GOOGL", "META", "NFLX", "CMCSA", "T", "VZ", "DIS"],
    "XLY": ["AMZN", "TSLA", "HD", "NKE", "MCD", "LOW", "SBUX"],
    "XLP": ["KO", "PEP", "PG", "WMT", "COST", "CL", "KMB", "MO", "MDLZ"],
    "XLV": ["JNJ", "UNH", "PFE", "MRK", "ABBV", "TMO", "ABT", "LLY", "BMY", "AMGN", "GILD"],
    "XLF": ["JPM", "BAC", "WFC", "GS", "MS", "C", "AXP", "BLK", "SCHW", "USB"],
    "XLE": ["XOM", "CVX", "COP", "SLB", "EOG", "MPC", "VLO"],
    "XLI": ["BA", "CAT", "GE", "HON", "UPS", "UNP", "MMM", "LMT", "RTX", "DE"],
    "XLB": ["LIN", "APD", "SHW", "DOW"],
    "XLU": ["NEE", "DUK", "SO", "D", "AEP", "EXC"],
}
ETFS = list(CONSTITUENTS.keys())
START, END = "2006-01-01", "2023-12-31"


def _etf_monthly():
    closes = {}
    for e in ETFS:
        d = fnspid.load_prices(e, adjusted=True)
        if not d.empty:
            closes[e] = d.loc[(d.index >= START) & (d.index <= END), "Close"]
    me = pd.DataFrame(closes).resample("ME").last()
    return me, me.pct_change()


def _ic(signal, fwd, name):
    common = signal.index.intersection(fwd.index)
    ics = []
    for m in common:
        s = signal.loc[m].dropna()
        f = fwd.loc[m].reindex(s.index).dropna()
        if len(f) < 5:
            continue
        ic, _ = spearmanr(s.reindex(f.index), f)
        if np.isfinite(ic):
            ics.append(ic)
    if len(ics) < 24:
        print(f"  {name:22s} insufficient")
        return None
    mic, ir = np.mean(ics), np.mean(ics) / np.std(ics) * np.sqrt(len(ics))
    print(f"  {name:22s} meanIC {mic:+.3f}  IC-IR {ir:+.2f}  (n={len(ics)})")
    return mic


def breadth_panel(ma=200):
    out = {}
    for e, stocks in CONSTITUENTS.items():
        flags = []
        for s in stocks:
            d = fnspid.load_prices(s, adjusted=True)
            if d.empty:
                continue
            c = d.loc[(d.index >= START) & (d.index <= END), "Close"]
            flags.append((c > c.rolling(ma).mean()).astype(float))
        if flags:
            out[e] = pd.concat(flags, axis=1).mean(axis=1).resample("ME").last()
    return pd.DataFrame(out)


def run():
    me, mret = _etf_monthly()
    fwd = mret.shift(-1)
    print("=== SIGNAL IC (vs next-month sector return) ===")

    mom = me.shift(1) / me.shift(12) - 1            # 12-1 momentum
    mom_ic = _ic(mom, fwd, "momentum 12-1")

    br200 = breadth_panel(200)
    br50 = breadth_panel(50)
    br200_ic = _ic(br200, fwd, "breadth >200d MA")
    br50_ic = _ic(br50, fwd, "breadth >50d MA")
    # breadth change (improving participation) often cleaner than level
    brchg_ic = _ic(br50.diff(3), fwd, "breadth 3m change")

    vol = mret.rolling(6).std()
    comp = -vol                                      # low vol = compressed = high signal
    _ic(comp, fwd, "compression (-vol) dir")
    fwd_abs = fwd.abs()
    _ic(comp, fwd_abs, "compression vs |fwd| mag")

    # crowding: momentum z-score across sectors; test the squared/extreme term
    z = (mom.sub(mom.mean(axis=1), axis=0)).div(mom.std(axis=1), axis=0)
    crowd_ic = _ic(-z.abs() * np.sign(z), fwd, "crowding fade-extreme")
    # forward return by momentum rank (reversal check)
    print("\n  forward 1m return by momentum rank (1=highest):")
    ranks = mom.rank(axis=1, ascending=False)
    for rk in range(1, min(6, len(ETFS) + 1)):
        mask = ranks == rk
        rr = fwd.where(mask).stack().mean() * 100
        print(f"    rank {rk}: {rr:+.2f}%")

    # ---- composite of the edges with real IC ----
    def z_(df):
        return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)

    comps = {"momentum": (mom, mom_ic), "breadth200": (br200, br200_ic),
             "breadth50": (br50, br50_ic)}
    use = {k: v for k, (v, ic) in comps.items() if ic is not None and ic > 0.01}
    composite = sum(z_(v) for v in use.values())
    print(f"\n=== COMPOSITE of {list(use.keys())} ===")
    _ic(composite, fwd, "composite")
    _strategy(me, mret, composite, "composite top-3")
    _strategy(me, mret, mom, "baseline momentum top-3")


def _strategy(me, mret, signal, label, top=3, cost_bps=3):
    spy = fnspid.load_prices("SPY", adjusted=True)
    spy_c = spy.loc[(spy.index >= START) & (spy.index <= END), "Close"]
    spy_m = spy_c.resample("ME").last()
    spy_ma = spy_c.rolling(200).mean().resample("ME").last()
    c = cost_bps / 10000.0
    rr, prev = [], set()
    for i in range(1, len(me)):
        s = signal.iloc[i - 1].dropna()
        if pd.notna(spy_ma.iloc[i - 1]) and spy_m.iloc[i - 1] < spy_ma.iloc[i - 1]:
            picks = []
        else:
            picks = list(s.sort_values(ascending=False).head(top).index)
        ret = mret.iloc[i][picks].mean() if picks else 0.0
        ret -= len(set(picks) ^ prev) / max(top, 1) * c
        prev = set(picks)
        rr.append(ret)
    r = pd.Series(rr).dropna()
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (12 / len(r)) - 1
    sharpe = (r.mean() * 12) / (r.std() * np.sqrt(12)) if r.std() > 0 else 0
    dd = (eq / eq.cummax() - 1).min()
    print(f"  {label:26s} CAGR {cagr*100:+5.1f}%  Sharpe {sharpe:4.2f}  maxDD {dd*100:6.1f}%")


if __name__ == "__main__":
    run()
