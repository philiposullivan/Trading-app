"""
Exposure-timing strategies (timing, not selection).

Implements volatility-targeted exposure with an optional trend filter and an
optional leverage cap (with realistic financing cost on leverage > 1x), plus a
time-series-momentum variant. Backtests any close series against buy-and-hold and
reports CAGR, vol, Sharpe, max drawdown, and the quarterly return distribution
(what actually matters for a 3-month projection).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrading import fnspid


def vol_managed(close, target_vol=0.15, lookback=20, max_lev=1.0, use_trend=True,
                trend_ma=200, trend_floor=0.0, cost_bps=2, financing=0.06):
    ret = close.pct_change()
    rv = ret.rolling(lookback).std() * np.sqrt(252)
    exp = (target_vol / rv).clip(upper=max_lev)
    if use_trend and len(close) > trend_ma:
        ma = close.rolling(trend_ma).mean()
        exp = exp.where(close >= ma, exp * trend_floor)
    exp = exp.shift(1).fillna(0.0)
    gross = exp * ret
    turn = exp.diff().abs().fillna(0.0)
    borrow = (exp - 1).clip(lower=0) * (financing / 252)
    net = gross - turn * (cost_bps / 10000.0) - borrow
    return net.dropna(), exp


def ts_momentum(close, lookback=120, max_lev=1.0, cost_bps=2, financing=0.06):
    ret = close.pct_change()
    sig = close.pct_change(lookback)
    exp = (sig > 0).astype(float) * max_lev
    exp = exp.shift(1).fillna(0.0)
    gross = exp * ret
    turn = exp.diff().abs().fillna(0.0)
    borrow = (exp - 1).clip(lower=0) * (financing / 252)
    return (gross - turn * (cost_bps / 10000.0) - borrow).dropna(), exp


def buy_hold(close):
    return close.pct_change().dropna()


def metrics(r):
    r = r.dropna()
    if len(r) < 30:
        return None
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(r)) - 1
    vol = r.std() * np.sqrt(252)
    sharpe = (r.mean() * 252) / vol if vol > 0 else 0.0
    dd = (eq / eq.cummax() - 1).min()
    q = (1 + r).resample("QE").prod() - 1 if hasattr(r.index, "freq") or True else None
    try:
        q = (1 + r).resample("QE").prod() - 1
    except Exception:
        q = (1 + r).resample("Q").prod() - 1
    return {
        "cagr": cagr * 100, "vol": vol * 100, "sharpe": sharpe,
        "maxdd": dd * 100, "final": eq.iloc[-1],
        "q_mean": q.mean() * 100, "q_med": q.median() * 100,
        "q_best": q.max() * 100, "q_worst": q.min() * 100,
        "q_winrate": (q > 0).mean() * 100, "n_q": len(q),
    }


def _print(name, m):
    if m is None:
        print(f"{name:28s} (insufficient data)")
        return
    print(f"{name:28s} CAGR {m['cagr']:+6.1f}%  vol {m['vol']:4.0f}%  "
          f"Sharpe {m['sharpe']:4.2f}  maxDD {m['maxdd']:6.1f}%  | "
          f"qtr mean {m['q_mean']:+5.1f}% med {m['q_med']:+5.1f}% "
          f"best {m['q_best']:+5.1f}% worst {m['q_worst']:+6.1f}% win {m['q_winrate']:3.0f}%")


def run_on(close, label="series"):
    close = close.dropna()
    print(f"\n=== {label}  ({close.index.min().date()} -> {close.index.max().date()}, "
          f"{len(close)} days) ===")
    _print("buy & hold", metrics(buy_hold(close)))
    for lev in (1.0, 1.5, 2.0, 3.0):
        r, _ = vol_managed(close, max_lev=lev, use_trend=True)
        _print(f"vol-managed+trend lev{lev:.0f}", metrics(r))
    r, _ = vol_managed(close, max_lev=1.0, use_trend=False)
    _print("vol-managed no-trend", metrics(r))
    r, _ = ts_momentum(close, max_lev=1.0)
    _print("ts-momentum 120d", metrics(r))


def run_spy(start="2000-01-01", end="2023-12-31"):
    spy = fnspid.load_prices("SPY")
    if spy.empty:
        print("No SPY in FNSPID.")
        return
    c = spy.loc[(spy.index >= start) & (spy.index <= end), "Close"]
    run_on(c, f"SPY {start[:4]}-{end[:4]}")


if __name__ == "__main__":
    run_spy("2000-01-01", "2023-12-31")
    run_spy("2020-01-01", "2023-12-31")
