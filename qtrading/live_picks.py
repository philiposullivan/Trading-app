from qtrading import config
"""
live_picks.py -- operationalises the STEP 20 deliverable into a deployable
monthly signal generator.

It computes the SAME composite the point-in-time book uses
    composite = z(mom 12-1) + z(26-week t-stat) - z(60-day overnight)
cross-sectionally on the CURRENT liquid universe (the unified yfinance-cached
adjusted prices, which run to the present, unlike FNSPID which stops at 2023),
then applies the 200d-MA SPY cash overlay that STEP 19/20 showed robustly halves
drawdown. Output is this month's top-N equal-weight picks plus the regime state.

Run:  python live_picks.py            # uses cached data/unified/*.csv
      python live_picks.py 15         # top-15 instead of top-20

On the user's machine `unified_prices.load` refreshes the cache from yfinance;
in the sandbox it reads whatever is cached (current to the last refresh).

This is a SIGNAL tool, not an order router. It prints target weights; the user
places the trades. Honest expectation (STEP 20): ~8% CAGR, Sharpe ~0.7,
maxDD ~-24%. It is index-like return at about half the drawdown, not 10%/qtr.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

DATA = config.PROJECT_ROOT / "data" / "unified"
TOP_N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SPY = "SPY"


def load_adj(ticker):
    p = DATA / f"{ticker}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col="Date", parse_dates=True).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if "AdjClose" in df.columns and "Close" in df.columns:
        return pd.DataFrame({"adj": df["AdjClose"], "open_raw": df["Open"],
                             "close_raw": df["Close"]})
    return None


def universe():
    names = sorted(p.stem for p in DATA.glob("*.csv") if p.stem != "_meta")
    return [n for n in names if n != SPY]


def build_signal(tickers):
    adj, opn, craw = {}, {}, {}
    for t in tickers:
        d = load_adj(t)
        if d is None or len(d) < 300:
            continue
        adj[t], opn[t], craw[t] = d["adj"], d["open_raw"], d["close_raw"]
    adj = pd.DataFrame(adj).sort_index()
    opn = pd.DataFrame(opn).reindex(adj.index)
    craw = pd.DataFrame(craw).reindex(adj.index)

    me = adj.resample("ME").last()
    wk = adj.resample("W-FRI").last().pct_change()
    on = (opn / craw.shift(1) - 1).rolling(60).sum().resample("ME").last()
    mom = me.shift(1) / me.shift(12) - 1     # 12-1 skip-month momentum, exact
    #                                          match to wide_universe_pit book
    tstat = (wk.rolling(26).mean() / wk.rolling(26).std()
             * np.sqrt(26)).resample("ME").last()

    def z(d):
        return d.sub(d.mean(axis=1), axis=0).div(
            d.std(axis=1).replace(0, np.nan), axis=0)

    composite = z(mom) + z(tstat) - z(on)
    return composite, me


def regime_state():
    d = load_adj(SPY)
    if d is None:
        return None, None, None
    c = d["adj"]
    ma200 = c.rolling(200).mean()
    return c.index[-1], bool(c.iloc[-1] >= ma200.iloc[-1]), \
        float(c.iloc[-1] / ma200.iloc[-1] - 1) * 100


def main():
    composite, me = build_signal(universe())
    asof = composite.dropna(how="all").index[-1]
    row = composite.loc[asof].dropna().sort_values(ascending=False)
    picks = row.head(TOP_N)
    spy_date, spy_above, spy_gap = regime_state()

    print("=" * 64)
    print("LIVE PICKS  (composite + 200d-MA overlay, STEP 20 book)")
    print("=" * 64)
    print(f"  signal as-of month-end : {asof.date()}")
    print(f"  universe scored        : {row.shape[0]} names")
    print(f"  SPY vs 200d-MA ({spy_date.date()}): "
          f"{'ABOVE +' if spy_above else 'BELOW '}{spy_gap:.1f}%")
    if spy_above:
        print(f"  REGIME = RISK-ON  -> deploy into the top-{TOP_N} below, equal weight")
        w = 100.0 / TOP_N
    else:
        print("  REGIME = RISK-OFF -> overlay says HOLD CASH this month "
              "(book flat); picks shown for reference only")
        w = 0.0

    print(f"\n  {'rank':>4}  {'ticker':<6} {'score':>7}  {'target_wt%':>10}")
    for i, (tk, sc) in enumerate(picks.items(), 1):
        print(f"  {i:>4}  {tk:<6} {sc:>+7.2f}  {w:>10.2f}")

    print(f"\n  Equal-weight top-{TOP_N}, rebalance monthly. Overlay flattens the "
          "book when SPY closes below its 200d MA (STEP 19/20: ~halves maxDD).")
    print("  Honest expectation: ~8% CAGR, Sharpe ~0.7, maxDD ~-24% (NOT 10%/qtr).")


if __name__ == "__main__":
    main()
