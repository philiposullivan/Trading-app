"""
Wider-universe cross-sectional composite: 200 stocks vs the 10-stock sector
ETF composite. Goal = attack BREADTH directly. More independent bets => more
chance to beat the 0.94 Sharpe ceiling.

Method:
  1. Use fnspid.liquid_universe(200) to get the 200 most-liquid historical names.
  2. Score the composite signal (mom + risk-adjusted mom - overnight-reversal)
     on each name monthly.
  3. Report cross-sectional IC, IR, and a top-decile / top-50 long-only backtest
     with vol-targeting and trend filter.
  4. Compare IC and Sharpe to the sector-level ceiling.

Survivorship caveat: FNSPID's full_history contains delisted/surviving names
for 1999-2023; this is NOT true point-in-time so results are biased upward.
We flag it and report the IC honestly, not the inflated CAGR.
"""
from __future__ import annotations
import os
os.environ.setdefault('FNSPID_DIR', 'FNSPID')

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qtrading import fnspid

START, END = "2006-01-01", "2023-12-31"


def _load_universe(tickers):
    """Return dict {ticker: {'close':Series, 'open':Series, 'close_raw':Series, 'volume':Series}}.
    Uses adjusted close/open for returns, raw close for overnight gap.
    """
    data = {}
    for t in tickers:
        c = fnspid.load_prices(t, adjusted=True)
        cr = fnspid.load_prices(t, adjusted=False)
        if c.empty or cr.empty or len(c) < 1500:
            continue
        data[t] = {
            "close": c.loc[(c.index >= START) & (c.index <= END), "Close"],
            "open": cr.loc[(cr.index >= START) & (cr.index <= END), "Open"],
            "close_raw": cr.loc[(cr.index >= START) & (cr.index <= END), "Close"],
            "volume": cr.loc[(cr.index >= START) & (cr.index <= END), "Volume"],
        }
    return pd.DataFrame({t: d["close"] for t, d in data.items()}), \
        pd.DataFrame({t: d["open"] for t, d in data.items()}), \
        pd.DataFrame({t: d["close_raw"] for t, d in data.items()}), \
        pd.DataFrame({t: d["volume"] for t, d in data.items()})


def composite_signal(close, open_raw, close_raw):
    """Composite = z(mom 12-1) + z(risk-adj mom 26w) - z(overnight 60d)."""
    me = close.resample("ME").last()
    wk = close.resample("W-FRI").last().pct_change()
    on = (open_raw / close_raw.shift(1) - 1).rolling(60).sum().resample("ME").last()
    mom = me.shift(1) / me.shift(12) - 1
    tstat = (wk.rolling(26).mean() / wk.rolling(26).std() * np.sqrt(26)).resample("ME").last()

    def z(d):
        return d.sub(d.mean(1), axis=0).div(d.std(1).replace(0, np.nan), axis=0)
    return z(mom) + z(tstat) - z(on), me


def cross_sectional_ic(signal, fwd, min_n=10):
    ics = []
    for m in signal.index.intersection(fwd.index):
        s = signal.loc[m].dropna()
        f = fwd.loc[m].reindex(s.index).dropna()
        if len(f) < min_n:
            continue
        ic, _ = spearmanr(s.reindex(f.index), f)
        if np.isfinite(ic):
            ics.append(ic)
    if len(ics) < 24:
        return None
    m = float(np.mean(ics))
    sd = float(np.std(ics))
    return {"mean_ic": m, "ir": m / sd * np.sqrt(len(ics)) if sd > 0 else 0,
            "n_months": len(ics)}


def backtest_top_n(close, sig, me, top=50, monthly_cost=10, crash_filter=True):
    """Long top-N names monthly, equal weight, cost per turnover fraction.
    Optional SPY trend crash filter."""
    mret = me.pct_change()
    spy = fnspid.load_prices("SPY", adjusted=True)
    spc = spy.loc[(spy.index >= START) & (spy.index <= END), "Close"]
    spm = spc.resample("ME").last()
    sma = spc.rolling(200).mean().resample("ME").last()
    c = monthly_cost / 10000.0
    rr, prev = [], set()
    for i in range(1, len(me)):
        if crash_filter and pd.notna(sma.iloc[i - 1]) and spm.iloc[i - 1] < sma.iloc[i - 1]:
            picks = []
        else:
            s = sig.iloc[i - 1].dropna()
            picks = list(s.sort_values(ascending=False).head(top).index)
        ret = mret.iloc[i][picks].mean() if picks else 0.0
        ret -= len(set(picks) ^ prev) / max(top, 1) * c
        prev = set(picks)
        rr.append(ret)
    r = pd.Series(rr, index=me.index[1:]).dropna()
    eq = (1 + r).cumprod()
    q = (1 + r).rolling(3).apply(np.prod, raw=True) - 1
    sh = (r.mean() * 12) / (r.std() * np.sqrt(12)) if r.std() > 0 else 0
    dd = (eq / eq.cummax() - 1).min()
    return {"cagr": (eq.iloc[-1]**(12/len(r))-1)*100, "sharpe": sh,
            "maxdd": dd*100, "avg_q": q.mean()*100, "median_q": q.median()*100,
            "best_q": q.max()*100, "worst_q": q.min()*100,
            "pct_q_ge10": (q >= 0.10).mean() * 100}


def run(universe_size=200, top_n=50):
    print(f"Loading top-{universe_size} liquid universe from FNSPID...")
    names = fnspid.liquid_universe(universe_size, verbose=False)
    print(f"Got {len(names)} tickers")
    close, opens, closeraw, vol = _load_universe(names)
    n_valid = close.notna().sum().sum()
    print(f"Loaded {close.shape[1]} tickers x {close.shape[0]} days "
          f"({n_valid} valid rows)")

    sig, me = composite_signal(close, opens, closeraw)
    fwd = me.pct_change().shift(-1)

    print("\n--- Cross-sectional IC of composite on stock universe ---")
    out = cross_sectional_ic(sig, fwd, min_n=30)
    if out:
        print(f"  Mean IC: {out['mean_ic']:+.4f}   IR: {out['ir']:+.2f}   "
              f"n_months: {out['n_months']}")
        print(f"  (Sector-level composite IC was +0.06; ceiling ~0.08.)")
    print(f"\n--- Top-{top_n} long-only backtest (crash filter on, cost 10bps) ---")
    bt = backtest_top_n(close, sig, me, top=top_n)
    print(f"  CAGR: {bt['cagr']:+.1f}%  Sharpe: {bt['sharpe']:.2f}  "
          f"maxDD: {bt['maxdd']:.1f}%")
    print(f"  Quarter: mean {bt['avg_q']:+.2f}% median {bt['median_q']:+.2f}% "
          f"best {bt['best_q']:+.2f}% worst {bt['worst_q']:+.2f}% "
          f"%>=10%: {bt['pct_q_ge10']:.0f}%")
    print("\n  WARNING: Survivorship-bias inflated. IC vs fwd returns is what to trust.")
    return out, bt


if __name__ == "__main__":
    run(universe_size=200, top_n=50)
