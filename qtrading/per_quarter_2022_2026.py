"""Per-quarter breakdown of composite + sectoretf strategies on 2024-2026."""
import os
os.environ['FNSPID_DIR'] = 'data/sector_history'

import numpy as np
import pandas as pd
from qtrading import fnspid
from qtrading.composite_strategy import composite_signal
from qtrading.sectoretf import ETFS, _closes


def quarterly_breakdown(r, label):
    r = r.dropna()
    q = (1 + r).resample('QE').prod() - 1
    df = pd.DataFrame({'qtr_ret': q})
    df['year'] = df.index.year
    df['qtr'] = df.index.quarter
    print("\n--- " + label + ": per-quarter returns ---")
    pivot = df.pivot_table(index='year', columns='qtr', values='qtr_ret') * 100
    yr = (1 + r).resample('YE').prod() - 1
    pivot['YEAR'] = yr.values * 100
    print(pivot.round(2).to_string())
    print("  Mean Q: {:+.2f}%   Median Q: {:+.2f}%   Best: {:+.2f}%   "
          "Worst: {:+.2f}%   %>=10%: {:.0f}%".format(
              q.mean()*100, q.median()*100, q.max()*100, q.min()*100,
              (q >= 0.10).mean()*100))


def composite_monthly(start, end, top=3, cost_bps=3):
    sig, me = composite_signal(start, end)
    mret = me.pct_change()
    spy = fnspid.load_prices('SPY', adjusted=True)
    sc = spy.loc[(spy.index >= start) & (spy.index <= end), 'Close']
    spm = sc.resample('ME').last()
    sma = sc.rolling(200).mean().resample('ME').last()
    c = cost_bps / 10000.0
    rr, prev, dates = [], set(), []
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
        dates.append(me.index[i])
    return pd.Series(rr, index=dates)


def sectoretf_monthly(start, end, lookback=120, top=3,
                      abs_filter=True, crash_filter=True, cost_bps=5):
    px = _closes(ETFS, start, end).dropna(how='all').ffill()
    spy = fnspid.load_prices('SPY')
    spy_c = spy.loc[(spy.index >= start) & (spy.index <= end), 'Close']
    spy_ma200 = spy_c.rolling(200).mean()
    me = px.resample('ME').last()
    mom = me / me.shift(lookback // 21) - 1
    monthly_ret = me.pct_change()
    spy_m = spy_c.resample('ME').last()
    spy_ma_m = spy_ma200.resample('ME').last()
    c = cost_bps / 10000.0
    strat, dates, prev = [], [], set()
    for i in range(1, len(me)):
        signal = mom.iloc[i - 1].dropna()
        if crash_filter and pd.notna(spy_ma_m.iloc[i - 1]) and spy_m.iloc[i - 1] < spy_ma_m.iloc[i - 1]:
            picks = []
        else:
            ranked = signal.sort_values(ascending=False)
            if abs_filter:
                ranked = ranked[ranked > 0]
            picks = list(ranked.head(top).index)
        if picks:
            r = monthly_ret.iloc[i][picks].mean() * (len(picks) / top)
        else:
            r = 0.0
        turn = len(set(picks) ^ prev) / max(top, 1)
        r -= turn * c
        prev = set(picks)
        strat.append(r)
        dates.append(me.index[i])
    return pd.Series(strat, index=dates)


def spy_monthly(start, end):
    spy = fnspid.load_prices('SPY', adjusted=True)
    sc = spy.loc[(spy.index >= start) & (spy.index <= end), 'Close']
    return sc.resample('ME').last().pct_change()


if __name__ == '__main__':
    start, end = '2022-06-01', '2026-12-31'
    print("=== Per-quarter returns: {}-{} ===".format(start[:4], end[:4]))
    quarterly_breakdown(composite_monthly(start, end),
                         "Composite (signal)")
    quarterly_breakdown(sectoretf_monthly(start, end),
                        "SectorETF dual-mom")
    quarterly_breakdown(spy_monthly(start, end), "SPY buy & hold")
