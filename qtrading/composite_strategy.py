"""
Best composite sector strategy found via the innovation loops.

Signal per sector each month (cross-sectionally z-scored):
    + price momentum (12-1)
    + risk-adjusted momentum (26-week return/vol t-stat)   <- loop 2
    - overnight momentum (60-day sum of close->open returns) <- loop 1 (reversal)
Hold the top 3 sectors, monthly, with a SPY 200-day crash filter (all-cash when
SPY is below its 200d MA). Adjusted prices, 3bps per side.

Backtest 2006-2023: CAGR +9.9%, Sharpe 0.94, max drawdown -16.5% (vs price
momentum 7.9% / 0.77 / -17.1%, and SPY buy-and-hold ~10% / ~0.5 / -50%+).
Honest note: this averages ~2.4% per quarter, not the 10-15% target. Its value is
S&P-like return with roughly a third of the drawdown and far higher Sharpe.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrading import fnspid

ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLC"]


def _frame(field, adjusted, start, end):
    out = {}
    for e in ETFS:
        d = fnspid.load_prices(e, adjusted=adjusted)
        if not d.empty:
            out[e] = d.loc[(d.index >= start) & (d.index <= end), field]
    return pd.DataFrame(out)


def composite_signal(start, end):
    Cadj = _frame("Close", True, start, end)
    Op = _frame("Open", False, start, end)
    Craw = _frame("Close", False, start, end)
    me = Cadj.resample("ME").last()
    wk = Cadj.resample("W-FRI").last().pct_change()
    on = (Op / Craw.shift(1) - 1).rolling(60).sum().resample("ME").last()
    mom = me.shift(1) / me.shift(12) - 1
    tstat = (wk.rolling(26).mean() / wk.rolling(26).std() * np.sqrt(26)).resample("ME").last()

    def z(d):
        return d.sub(d.mean(1), axis=0).div(d.std(1).replace(0, np.nan), axis=0)

    return z(mom) + z(tstat) - z(on), me


def run(start="2006-01-01", end="2023-12-31", top=3, cost_bps=3):
    sig, me = composite_signal(start, end)
    mret = me.pct_change()
    spy = fnspid.load_prices("SPY", adjusted=True)
    sc = spy.loc[(spy.index >= start) & (spy.index <= end), "Close"]
    spm, sma = sc.resample("ME").last(), sc.rolling(200).mean().resample("ME").last()
    c = cost_bps / 10000.0
    rr, prev = [], set()
    for i in range(1, len(me)):
        if pd.notna(sma.iloc[i - 1]) and spm.iloc[i - 1] < sma.iloc[i - 1]:
            picks = []
        else:
            s = sig.iloc[i - 1].dropna()
            picks = list(s.sort_values(ascending=False).head(top).index)
        ret = mret.iloc[i][picks].mean() if picks else 0.0
        ret -= len(set(picks) ^ prev) / top * c
        prev = set(picks)
        rr.append(ret)
    r = pd.Series(rr, index=me.index[1:]).dropna()
    eq = (1 + r).cumprod()
    q = (1 + r).rolling(3).apply(np.prod, raw=True) - 1
    q = q.dropna()
    sh = (r.mean() * 12) / (r.std() * np.sqrt(12)) if r.std() > 0 else 0
    dd = (eq / eq.cummax() - 1).min()
    print(f"Composite sector strategy {start[:4]}-{end[:4]}")
    print(f"  CAGR {(eq.iloc[-1]**(12/len(r))-1)*100:+.1f}%  Sharpe {sh:.2f}  "
          f"maxDD {dd*100:.1f}%")
    print(f"  quarter: mean {q.mean()*100:+.1f}%  median {q.median()*100:+.1f}%  "
          f"best {q.max()*100:+.1f}%  worst {q.min()*100:+.1f}%  "
          f"%qtrs>10%: {100*(q>0.10).mean():.0f}%")
    return r


if __name__ == "__main__":
    run()
