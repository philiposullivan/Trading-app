"""
Sector-ETF dual-momentum rotation with drawdown control.

Uses the 11 SPDR sector ETFs. An ETF price series is inherently point-in-time
(the fund rebalances its own holdings), so this removes the survivorship bias of
hand-built sector baskets. Each month:
  - relative momentum: rank the ETFs by trailing return,
  - absolute momentum: only hold an ETF if its trailing return is positive,
    otherwise that sleeve goes to cash (this is the drawdown control),
  - optional crash filter: if SPY is below its 200-day MA, force all-cash.
Equal-weight the chosen sleeves, hold one month, charge turnover cost, compare to
SPY buy-and-hold.

  python sectoretf.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrading import fnspid

ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]


def _closes(tickers, start, end):
    cols = {}
    for t in tickers:
        d = fnspid.load_prices(t)
        if d.empty:
            continue
        cols[t] = d.loc[(d.index >= start) & (d.index <= end), "Close"]
    return pd.DataFrame(cols).sort_index()


def _metrics(monthly_ret, label, periods=12):
    r = pd.Series(monthly_ret).dropna()
    if len(r) < 6:
        print(f"{label:30s} (insufficient)")
        return
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (periods / len(r)) - 1
    vol = r.std() * np.sqrt(periods)
    sharpe = (r.mean() * periods) / vol if vol > 0 else 0
    dd = (eq / eq.cummax() - 1).min()
    q = (1 + r).rolling(3).apply(np.prod, raw=True) - 1
    q = q.dropna()
    print(f"{label:30s} CAGR {cagr*100:+6.1f}%  vol {vol*100:4.0f}%  Sharpe {sharpe:4.2f}  "
          f"maxDD {dd*100:6.1f}%  | qtr mean {q.mean()*100:+5.1f}% best {q.max()*100:+5.1f}% "
          f"worst {q.min()*100:+6.1f}%")


def run(start="2000-01-01", end="2023-12-31", lookback=120, top=3,
        abs_filter=True, crash_filter=True, cost_bps=5):
    px = _closes(ETFS, start, end).dropna(how="all")
    px = px.ffill()
    spy = fnspid.load_prices("SPY")
    spy_c = spy.loc[(spy.index >= start) & (spy.index <= end), "Close"]
    spy_ma200 = spy_c.rolling(200).mean()

    me = px.resample("ME").last()
    mom = me / me.shift(lookback // 21) - 1   # ~lookback trading days in months
    monthly_ret = me.pct_change()
    spy_m = spy_c.resample("ME").last()
    spy_ma_m = spy_ma200.resample("ME").last()
    spy_mret = spy_m.pct_change()

    c = cost_bps / 10000.0
    strat, bench, dates = [], [], []
    prev = set()
    for i in range(1, len(me)):
        dt = me.index[i]
        signal = mom.iloc[i - 1].dropna()   # last month's momentum (no lookahead)
        if crash_filter and pd.notna(spy_ma_m.iloc[i - 1]) and spy_m.iloc[i - 1] < spy_ma_m.iloc[i - 1]:
            picks = []
        else:
            ranked = signal.sort_values(ascending=False)
            if abs_filter:
                ranked = ranked[ranked > 0]
            picks = list(ranked.head(top).index)
        # equal weight across `top` sleeves; empty sleeves = cash (0 return)
        if picks:
            r = monthly_ret.iloc[i][picks].mean() * (len(picks) / top)
        else:
            r = 0.0
        turn = len(set(picks) ^ prev) / max(top, 1)
        r -= turn * c
        prev = set(picks)
        strat.append(r)
        bench.append(spy_mret.iloc[i] if i < len(spy_mret) else np.nan)
        dates.append(dt)

    strat = pd.Series(strat, index=dates)
    bench = pd.Series(bench, index=dates)
    print(f"\n=== Sector-ETF dual momentum  {start[:4]}-{end[:4]}  "
          f"(lookback {lookback}d, top {top}, abs_filter={abs_filter}, crash_filter={crash_filter}) ===")
    _metrics(strat, "sector dual-momentum")
    _metrics(bench, "SPY buy & hold")
    # per-year
    yr = pd.DataFrame({"strat": strat, "spy": bench})
    yr_ret = yr.resample("YE").apply(lambda x: (1 + x).prod() - 1) * 100
    print("  year   strat    SPY")
    for d, row in yr_ret.iterrows():
        print(f"  {d.year}  {row['strat']:+7.1f}% {row['spy']:+7.1f}%")
    s_eq = (1 + strat).prod()
    b_eq = (1 + bench).prod()
    print(f"  cumulative: strat {s_eq*100:.0f}e  SPY {b_eq*100:.0f}e")


if __name__ == "__main__":
    run("2000-01-01", "2023-12-31")
    run("2020-01-01", "2023-12-31")
