"""
Market-regime signals from a broad-market proxy (SPY by default).

The idea you suggested: read the trend over several windows (30, 60, 100 trading
days) to tell what regime the market is in, instead of one fixed switch. This
module turns SPY into:
  - returns over 30 / 60 / 100 days,
  - flags for SPY above its 30 / 60 / 100-day moving averages,
  - a 0-3 regime score (how many of those MAs it is above),
  - spy_bull: the long-only trend gate (SPY above its 100-day MA).

These become features the model can learn from, and spy_bull is used as a hard
gate so the strategy sits out risk-off periods.
"""

from __future__ import annotations

import pandas as pd

from qtrading import config
from qtrading import fnspid

REGIME_FEATURE_COLUMNS = [
    "spy_ret_30", "spy_ret_60", "spy_ret_100",
    "spy_above_ma30", "spy_above_ma60", "spy_above_ma100",
    "spy_regime_score",
]
GATE_COLUMN = "spy_bull"

_cache = {}


def regime_frame(proxy=None):
    """DataFrame indexed by date with regime features + the spy_bull gate."""
    proxy = proxy or config.REGIME_PROXY
    if proxy in _cache:
        return _cache[proxy]

    df = fnspid.load_prices(proxy)
    if df.empty:
        _cache[proxy] = pd.DataFrame()
        return _cache[proxy]

    c = df["Close"].astype(float)
    out = pd.DataFrame(index=df.index)
    out["spy_ret_30"] = c.pct_change(30) * 100
    out["spy_ret_60"] = c.pct_change(60) * 100
    out["spy_ret_100"] = c.pct_change(100) * 100
    out["spy_above_ma30"] = (c > c.rolling(30).mean()).astype(int)
    out["spy_above_ma60"] = (c > c.rolling(60).mean()).astype(int)
    out["spy_above_ma100"] = (c > c.rolling(100).mean()).astype(int)
    out["spy_regime_score"] = out[["spy_above_ma30", "spy_above_ma60",
                                   "spy_above_ma100"]].sum(axis=1)
    out["spy_bull"] = out["spy_above_ma100"]
    out.index.name = "date"
    out = out.dropna()
    _cache[proxy] = out
    return out


def available(proxy=None):
    proxy = proxy or config.REGIME_PROXY
    return fnspid.has_prices(proxy)
