"""
Stacked strategy: sector-ETF momentum composite + per-book vol-targeting.

This is the previously-UNTESTED combination of the two real edges the project
found:

  1. Sector/factor momentum composite (composite_strategy.composite_signal) —
     real IC across all lookback/top-N settings, beats SPY OOS 2020-23.
  2. Realized-vol targeting (volstrat.vol_managed) — raises Sharpe by scaling
     exposure UP when vol is low and DOWN when vol is high; the only risk
     control that empirically beats buy & hold on a risk-adjusted basis.

Each lever alone caps at ~2.4-3.5%/quarter (composite) and ~2.6%/quarter
(vol-targeted SPY). Stacking them cannot break the math (Sharpe is fixed), but
it can deliver the composite's higher-Sharpe return AT LOWER DRAWDOWN by
scaling exposure with realized vol. That is the honest, achievable improvement.

The 10-15%/quarter target remains out of reach with daily public data; the
explanation is in data/impossibility_argument.txt. This module exists to pin
down the honest best-case number, not to relitigate it.

Run:
    python stacked_strategy.py            # full 2006-2023
    python stacked_strategy.py 2020 2023  # OOS window
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrading import fnspid
from qtrading.composite_strategy import composite_signal, ETFS


def _spy_monthly(start, end):
    spy = fnspid.load_prices("SPY", adjusted=True)
    sc = spy.loc[(spy.index >= start) & (spy.index <= end), "Close"]
    return sc.resample("ME").last()


def _month_to_daily_returns(mret):
    """Expand monthly returns to a daily series aligned to the calendar.
    We don't need fractional months — we just need a continuous series to apply
    a daily vol-targeting overlay; using month-end-to-month-end realized monthly
    returns is fine for measuring the aggregate strategy stats."""
    return mret.resample("D").ffill()


def stacked_run(start="2006-01-01", end="2023-12-31", top=3, sec_cost_bps=3,
                target_vol=0.15, vol_lookback=21, max_lev=1.5,
                use_trend=True, trend_ma=200, trend_floor=0.0,
                rebal_cost_bps=2, financing=0.06):
    """
    Sector composite (monthly) + vol-targeted exposure scaling (daily).

    Steps:
      1. Select top-`top` sectors monthly using the composite signal.
      2. Scale the whole book daily by target_vol / recent realized vol
         of the sector book, capped at max_lev. Trend filter floors exposure
         to trend_floor when SPY < 200d MA.

    Returns a dict of metrics plus the daily return series.
    """
    sig, me = composite_signal(start, end)

    # SPY trend + crash filter on monthly grid
    sc = _spy_monthly(start, end)
    sma = sc.rolling(200 // 21).mean()  # ~10-month MA proxy for 200d

    # ---- Build ONE continuous daily price series of the rebalanced book ----
    # Walk month by month; pick top-N sectors; the book's daily return is the
    # equal-weight average of held-sector daily returns. Cost is charged on
    # turnover at the rebalance (charged as a one-shot return hit on the first
    # day of the new month). We chain the daily returns into a single series.
    spy_daily = fnspid.load_prices("SPY", adjusted=True)
    spy_daily_close = spy_daily.loc[(spy_daily.index >= start) &
                                     (spy_daily.index <= end), "Close"]

    # Pre-load all sector ETF daily closes
    sector_daily = {}
    for e in ETFS:
        d = fnspid.load_prices(e, adjusted=True)
        if not d.empty:
            sector_daily[e] = d.loc[(d.index >= start) & (d.index <= end), "Close"]
    sector_daily = pd.DataFrame(sector_daily).sort_index()

    daily_rets = []          # list of (date, daily_return_series_Series)
    prev_picks = set()
    c = sec_cost_bps / 10000.0
    me_dates = me.index
    for i in range(1, len(me_dates)):
        prev_date, date = me_dates[i - 1], me_dates[i]

        # crash filter
        if pd.notna(sma.iloc[i - 1]) and sc.iloc[i - 1] < sma.iloc[i - 1]:
            picks = []
        else:
            s = sig.iloc[i - 1].dropna()
            picks = list(s.sort_values(ascending=False).head(top).index)

        # Daily returns of picks held through this month (trading days only)
        seg = sector_daily.loc[(sector_daily.index > prev_date) &
                               (sector_daily.index <= date)]
        if picks and not seg.empty:
            rets = seg[picks].pct_change().dropna(how="all")
            book_ret = rets.mean(axis=1)
        else:
            book_ret = pd.Series(0.0, index=seg.index)

        # Turnover cost charged on the FIRST day of the new holding period
        turn = len(set(picks) ^ prev_picks) / max(top, 1)
        if len(book_ret) > 0:
            book_ret.iloc[0] -= turn * c
        daily_rets.append(book_ret)
        prev_picks = set(picks)

    daily = pd.concat(daily_rets).sort_index()
    daily = daily[~daily.index.duplicated(keep="last")]
    if daily.empty:
        return None, None

    # ---- Apply vol-targeting to the daily book return series ----
    rv = daily.rolling(vol_lookback).std() * np.sqrt(252)
    exp = (target_vol / rv.replace(0, np.nan)).clip(upper=max_lev)
    if use_trend:
        ma = spy_daily_close.reindex(daily.index).rolling(trend_ma).mean()
        trend_below = spy_daily_close.reindex(daily.index) < ma
        exp = exp.where(~trend_below.fillna(False), exp * trend_floor)

    exp = exp.shift(1).fillna(0.0)
    gross = exp * daily
    turn = exp.diff().abs().fillna(0.0)
    borrow = (exp - 1).clip(lower=0) * (financing / 252)
    net = (gross - turn * (rebal_cost_bps / 10000.0) - borrow).dropna()

    return _metrics(net, "stacked"), net


def _print(name, m):
    if m is None:
        print(f"{name:24s} (insufficient data)")
        return
    print(f"{name:24s} CAGR {m['cagr']:+6.1f}%  vol {m['vol']:4.0f}%  "
          f"Sharpe {m['sharpe']:4.2f}  maxDD {m['maxdd']:6.1f}%  | "
          f"qtr mean {m['q_mean']:+5.1f}% med {m['q_med']:+5.1f}% "
          f"best {m['q_best']:+5.1f}% worst {m['q_worst']:+6.1f}% "
          f"win {m['q_winrate']:3.0f}%  %qtrs>=10%: {m['q_ge10']:3.0f}%")


def _metrics(r, name=""):
    r = r.dropna()
    if len(r) < 60:
        return None
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(r)) - 1
    vol = r.std() * np.sqrt(252)
    sharpe = (r.mean() * 252) / vol if vol > 0 else 0.0
    dd = (eq / eq.cummax() - 1).min()
    try:
        q = (1 + r).resample("QE").prod() - 1
    except Exception:
        q = (1 + r).resample("Q").prod() - 1
    return {
        "cagr": cagr * 100, "vol": vol * 100, "sharpe": sharpe,
        "maxdd": dd * 100, "final": eq.iloc[-1],
        "q_mean": q.mean() * 100, "q_med": q.median() * 100,
        "q_best": q.max() * 100, "q_worst": q.min() * 100,
        "q_winrate": (q > 0).mean() * 100, "q_ge10": (q >= 0.10).mean() * 100,
        "n_q": len(q),
    }


def run(start="2006-01-01", end="2023-12-31", **kw):
    print(f"\n=== Stacked sector composite + vol-targeting  {start[:4]}-{end[:4]} ===")
    # Baseline: composite only (monthly grid)
    from qtrading.composite_strategy import run as composite_run
    print("-- benchmark: composite only (no vol-target) --")
    composite_run(start=start, end=end)

    # Composite+vol-target sweep
    print("-- stacked strategy sweep --")
    for target_vol in (0.10, 0.15, 0.20, 0.30):
        for max_lev in (1.0, 1.5, 2.0):
            m, _ = stacked_run(start=start, end=end, target_vol=target_vol,
                               max_lev=max_lev, **kw)
            _print(f"  tv{target_vol:.2f} lev{max_lev:.1f}", m)


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        run(start=f"{sys.argv[1]}-01-01", end=f"{sys.argv[2]}-12-31")
    else:
        run()
