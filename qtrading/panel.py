"""
Cross-sectional panel for short-term trading.

Short-horizon equity alpha is mostly CROSS-SECTIONAL: how a stock moves relative
to its peers, not its absolute move. So on top of the usual per-ticker time-series
features we add, per date and across the whole universe:
  - rank-within-date of recent returns (momentum and short-term reversal),
  - rank of volatility and volume,
  - excess return vs the cross-sectional mean.

The target is RELATIVE: was this name in the top third of forward H-day returns
across the universe that day (1), the bottom third (0), or the middle (dropped)?
That maps directly to a long-short book. The raw forward return is kept for the
backtest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrading import features as feat
from qtrading import fnspid

try:
    from qtrading import unified_prices as up
    _HAS_UP = True
except Exception:
    up = None
    _HAS_UP = False

TS_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d", "ret_60d", "volatility_20d", "rsi_14",
    "dist_from_ma10_pct", "dist_from_ma20_pct", "dist_from_ma50_pct",
    "volume_ratio", "gap_count_5d", "range_5d",
]
XS_FEATURES = [
    "xs_ret5_rank", "xs_ret20_rank", "xs_ret60_rank", "xs_vol_rank",
    "xs_volume_rank", "xs_rsi_rank", "xs_ret5_excess",
]
FEATURES = TS_FEATURES + XS_FEATURES


def _per_ticker(df):
    di = feat.add_indicators(df)
    c = df["Close"].astype(float)
    di["ret_60d"] = c.pct_change(60) * 100
    di["range_5d"] = (df["High"].rolling(5).max() / df["Low"].rolling(5).min() - 1) * 100
    return di


def build_panel(tickers, horizon=5, min_names=15, verbose=True,
                source="unified", adjusted=True):
    """Build the cross-sectional panel.

    source='unified' (default) uses `unified_prices` (yfinance-first, full
    timeline back to 1980 including 2024-2026). source='fnspid' falls back to
    the legacy FNSPID-only path.
    """
    frames = []
    for t in tickers:
        if source == "unified" and _HAS_UP:
            df = up.load(t, adjusted=adjusted)
        else:
            df = fnspid.load_prices(t)
        if df.empty or len(df) < 130:
            continue
        di = _per_ticker(df)
        close = df["Close"].to_numpy(float)
        fwd = np.full(len(df), np.nan)
        if len(df) > horizon:
            fwd[:-horizon] = (close[horizon:] / close[:-horizon] - 1) * 100
        sub = pd.DataFrame({"date": df.index, "ticker": t, "fwd_ret": fwd})
        for col in TS_FEATURES:
            sub[col] = di[col].to_numpy(float) if col in di.columns else np.nan
        frames.append(sub)
    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.dropna(subset=TS_FEATURES)

    g = panel.groupby("date")
    panel["xs_ret5_rank"] = g["ret_5d"].rank(pct=True)
    panel["xs_ret20_rank"] = g["ret_20d"].rank(pct=True)
    panel["xs_ret60_rank"] = g["ret_60d"].rank(pct=True)
    panel["xs_vol_rank"] = g["volatility_20d"].rank(pct=True)
    panel["xs_volume_rank"] = g["volume_ratio"].rank(pct=True)
    panel["xs_rsi_rank"] = g["rsi_14"].rank(pct=True)
    panel["xs_ret5_excess"] = panel["ret_5d"] - g["ret_5d"].transform("mean")

    # require a minimum cross-section each date (ranks need breadth)
    cnt = panel.groupby("date")["ticker"].transform("count")
    panel = panel[cnt >= min_names].copy()

    # relative target on forward return (top third = 1, bottom third = 0,
    # middle third dropped -> maps directly to a long/short book).
    # NOTE: this tail was reconstructed on 2026-06-19 after the file was found
    # truncated mid-line (prior session's interrupted write). The feature block
    # above is original; ev_strategy only consumes fwd_ret + FEATURES, which are
    # unaffected. The `target` column is used by cross-sectional classifiers.
    labeled = panel.dropna(subset=["fwd_ret"]).copy()
    grp = labeled.groupby("date")["fwd_ret"]
    hi = grp.transform(lambda s: s.quantile(2.0 / 3.0))
    lo = grp.transform(lambda s: s.quantile(1.0 / 3.0))
    tgt = pd.Series(np.nan, index=labeled.index, dtype=float)
    tgt[labeled["fwd_ret"] >= hi] = 1.0
    tgt[labeled["fwd_ret"] <= lo] = 0.0
    panel["target"] = np.nan
    panel.loc[labeled.index, "target"] = tgt
    return panel
    labeled = panel.dropna(subset=["fwd_ret"]).copy()
    fr = labeled.groupby("date")["fwd_ret"].rank(pct=True)
    labeled["rel_target"] = np.where(fr >= 0.66, 1.0,
                                     np.where(fr <= 0.34, 0.0, np.nan))
    panel = panel.merge(
        labeled[["date", "ticker", "rel_target"]], on=["date", "ticker"], how="left")

    if verbose:
        n_dates = panel["date"].nunique()
        print(f"  panel: {len(panel)} rows, {panel['ticker'].nunique()} tickers, "
              f"{n_dates} dates")
    return panel
