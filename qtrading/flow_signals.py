"""
Non-obvious, mechanism-driven signals (not textbook factors).

1) Forced-flow calendar pressure (turn-of-month + quarter-end). Pension and
   target-date funds rebalance on calendar dates regardless of price, creating
   mechanical buying pressure around month-end. This is hard to arbitrage away
   because the flows are forced. We measure the premium and trade only those days.

2) Underreaction drift after shocks (PEAD proxy). The market underreacts to
   surprises; we proxy a surprise with a large overnight gap (open vs prior close)
   and measure whether price keeps drifting in the gap's direction.

Everything uses adjusted daily prices. No leverage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrading import fnspid


def _sharpe(r):
    r = pd.Series(r).dropna()
    return (r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0


def turn_of_month(ticker="SPY", start="2000-01-01", end="2023-12-31",
                  first_n=3, cost_bps=2):
    """Trade only the last day of the month + first `first_n` days of next."""
    c = fnspid.load_prices(ticker, adjusted=True)
    c = c.loc[(c.index >= start) & (c.index <= end), "Close"]
    r = c.pct_change()
    df = pd.DataFrame({"r": r}).dropna()
    df["ym"] = df.index.to_period("M")
    df["dom_fwd"] = df.groupby("ym").cumcount()          # 0 = first trading day
    df["dom_rev"] = df.groupby("ym").cumcount(ascending=False)  # 0 = last
    in_tom = (df["dom_rev"] == 0) | (df["dom_fwd"] < first_n)

    tom_ret = df.loc[in_tom, "r"]
    rest_ret = df.loc[~in_tom, "r"]
    # strategy: in market only on TOM days, ~1 round trip per month
    strat = df["r"].where(in_tom, 0.0).copy()
    switches = in_tom.astype(int).diff().abs().fillna(0)
    strat = strat - switches * (cost_bps / 10000.0)

    days = len(df)
    tom_days = int(in_tom.sum())
    eq_s = (1 + strat).prod()
    eq_b = (1 + df["r"]).prod()
    ann_s = eq_s ** (252 / days) - 1
    ann_b = eq_b ** (252 / days) - 1
    print(f"[turn-of-month] {ticker} {start[:4]}-{end[:4]}  (last day + first {first_n})")
    print(f"  TOM days {tom_days}/{days} ({tom_days/days:.0%} of time), "
          f"avg TOM day {tom_ret.mean()*100:+.3f}%  vs rest {rest_ret.mean()*100:+.3f}%")
    print(f"  TOM-only strat: ann {ann_s*100:+.1f}%  Sharpe {_sharpe(strat):.2f}  "
          f"(in market {tom_days/days:.0%} of time)")
    print(f"  buy & hold    : ann {ann_b*100:+.1f}%  Sharpe {_sharpe(df['r']):.2f}")
    # rest-of-month captures how much return happens OUTSIDE the TOM window
    print(f"  rest-of-month return captured: ann {((1+rest_ret).prod()**(252/days)-1)*100:+.1f}%")


def quarter_end(ticker="SPY", start="2000-01-01", end="2023-12-31"):
    c = fnspid.load_prices(ticker, adjusted=True)
    c = c.loc[(c.index >= start) & (c.index <= end), "Close"]
    r = c.pct_change().dropna()
    df = pd.DataFrame({"r": r})
    df["q"] = df.index.to_period("Q")
    df["dq_rev"] = df.groupby("q").cumcount(ascending=False)
    last5 = df["dq_rev"] < 5
    print(f"[quarter-end] {ticker}: last 5 days of quarter avg {df.loc[last5,'r'].mean()*100:+.3f}%"
          f"  vs other days {df.loc[~last5,'r'].mean()*100:+.3f}%")


def gap_drift(tickers, start="2005-01-01", end="2023-12-31", gap=3.0, fwd=10):
    """PEAD proxy: forward `fwd`-day drift after a >|gap|% overnight move."""
    up_f, dn_f, up_n, dn_n = [], [], 0, 0
    for t in tickers:
        d = fnspid.load_prices(t, adjusted=True)
        d = d.loc[(d.index >= start) & (d.index <= end)]
        if len(d) < 100:
            continue
        o = d["Open"].to_numpy(float)
        c = d["Close"].to_numpy(float)
        gp = (o[1:] / c[:-1] - 1) * 100  # overnight gap at day i (i from 1)
        for i in range(1, len(d) - fwd):
            g = gp[i - 1]
            if abs(g) < gap:
                continue
            fr = (c[i + fwd] / c[i] - 1) * 100  # drift from gap-day close
            if g > 0:
                up_f.append(fr); up_n += 1
            else:
                dn_f.append(fr); dn_n += 1
    print(f"[gap-drift / PEAD proxy] gap>|{gap}%|, forward {fwd}d, {len(tickers)} stocks")
    print(f"  after UP gaps   (n={up_n}): mean fwd {np.mean(up_f):+.2f}%  "
          f"win {100*np.mean(np.array(up_f)>0):.0f}%")
    print(f"  after DOWN gaps (n={dn_n}): mean fwd {np.mean(dn_f):+.2f}%  "
          f"win {100*np.mean(np.array(dn_f)>0):.0f}%")
    print("  (PEAD predicts up gaps drift up, down gaps drift down)")
