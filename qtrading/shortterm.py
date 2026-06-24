"""
Short-term, cross-sectional, market-neutral walk-forward.

Each test year is traded with a model trained only on prior data. The target is
relative (top vs bottom third of forward H-day returns), so the model ranks the
universe. Every H days we rebalance: long the top quantile, short the bottom
quantile, dollar-neutral, hold H days, pay turnover costs. Because it is
market-neutral it can make money when the market falls -- the whole point.

Reports, per model, the L/S book and a long-only top-quantile variant against
SPY buy-and-hold, per year and cumulative.

  python shortterm.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrading import config
from qtrading import fnspid
from qtrading import panel as pan


def _make(model):
    from sklearn.ensemble import (RandomForestClassifier,
                                  HistGradientBoostingClassifier)
    if model == "rf":
        return RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=25,
            class_weight="balanced", random_state=42, n_jobs=-1)
    if model == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=300,
            l2_regularization=1.0, random_state=42)
    raise ValueError(model)


def _fit_score(model, Xtr, ytr, Xte):
    if model == "ensemble":
        p = np.zeros(len(Xte))
        for m in ("rf", "hgb"):
            clf = _make(m)
            clf.fit(Xtr, ytr)
            p += clf.predict_proba(Xte)[:, 1]
        return p / 2.0
    clf = _make(model)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def _ls_year(df, horizon, quantile, cost_bps):
    df = df.dropna(subset=["fwd_ret"])
    if df.empty:
        return 0.0, 0.0, 0
    dates = np.sort(df["date"].unique())[::horizon]
    cost = 2 * cost_bps / 100.0  # percent per rebalance (round trip, gross 1.0)
    ls_cum, lo_cum, n = 1.0, 1.0, 0
    for d in dates:
        snap = df[df["date"] == d]
        if len(snap) < 6:
            continue
        k = max(1, int(quantile * len(snap)))
        s = snap.sort_values("score")
        longs = s.tail(k)["fwd_ret"].mean()
        shorts = s.head(k)["fwd_ret"].mean()
        ls = 0.5 * longs - 0.5 * shorts - cost
        lo = longs - cost
        ls_cum *= (1 + ls / 100.0)
        lo_cum *= (1 + lo / 100.0)
        n += 1
    return (ls_cum - 1) * 100, (lo_cum - 1) * 100, n


def _spy_year(spy, year):
    if spy is None or spy.empty:
        return None
    s = spy.loc[(spy.index >= f"{year}-01-01") & (spy.index <= f"{year}-12-31"), "Close"]
    return float(s.iloc[-1] / s.iloc[0] - 1) * 100 if len(s) > 1 else None


def run(tickers=None, start_year=2014, end_year=2023, horizon=5, quantile=0.2,
        cost_bps=10, models=("hgb", "rf", "ensemble"), train_step=2,
        train_min=4000, verbose=True):
    tickers = tickers or config.DEFAULT_UNIVERSE
    tickers = [t for t in tickers if fnspid.has_prices(t)]
    if len(tickers) < 8:
        print(f"Only {len(tickers)} tickers found; cross-sectional needs breadth. "
              "Point FNSPID_DIR at the full archive.")
    print(f"Building panel for {len(tickers)} tickers, horizon {horizon}d ...")
    panel = pan.build_panel(tickers, horizon=horizon, verbose=verbose)
    if panel.empty:
        print("Empty panel.")
        return
    feats = pan.FEATURES
    spy = fnspid.load_prices("SPY")

    spy_cum = 1.0
    spy_by_year = {}
    for year in range(start_year, end_year + 1):
        r = _spy_year(spy, year)
        if r is not None:
            spy_by_year[year] = r
            spy_cum *= (1 + r / 100.0)

    print(f"\nSPY buy-and-hold {start_year}-{end_year}: "
          f"100e -> {spy_cum * 100:.0f}e\n")
    print(f"{'model':>9} | {'L/S cum':>8} | {'long-only cum':>13} | "
          f"{'L/S beats SPY?':>13}")

    for model in models:
        ls_cum, lo_cum = 1.0, 1.0
        per_year = []
        for year in range(start_year, end_year + 1):
            ys = pd.Timestamp(f"{year}-01-01")
            ye = pd.Timestamp(f"{year}-12-31")
            tr = panel[(panel["date"] < ys)].dropna(subset=["rel_target"])
            if train_step > 1:
                tr = tr.iloc[::train_step]
            te = panel[(panel["date"] >= ys) & (panel["date"] <= ye)]
            if len(tr) < train_min or len(te) < 50 or tr["rel_target"].nunique() < 2:
                continue
            score = _fit_score(model, tr[feats], tr["rel_target"].astype(int), te[feats])
            te = te.assign(score=score)
            ls, lo, n = _ls_year(te, horizon, quantile, cost_bps)
            ls_cum *= (1 + ls / 100.0)
            lo_cum *= (1 + lo / 100.0)
            per_year.append((year, ls, lo, spy_by_year.get(year), n))

        beat = sum(1 for _, ls, _, sp, _ in per_year if sp is not None and ls > sp)
        print(f"{model:>9} | {ls_cum * 100:>7.0f}e | {lo_cum * 100:>12.0f}e | "
              f"{beat}/{len(per_year)} years")
        if verbose and model == models[0]:
            print(f"   per-year ({model}):  year  L/S%   long%   SPY%   rebals")
            for year, ls, lo, sp, n in per_year:
                sps = f"{sp:+6.1f}" if sp is not None else "   n/a"
                print(f"                       {year}  {ls:+6.1f} {lo:+6.1f} {sps}   {n}")

    print("\nMarket-neutral L/S is the line that matters: if 'L/S cum' clears SPY")
    print("and holds up in down years, the cross-sectional signal is a real edge")
    print("after costs. Long-only cum is directional, for reference.")


if __name__ == "__main__":
    run()
