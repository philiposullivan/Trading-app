"""
Expected-value strategy. No AUC anywhere.

The model is a REGRESSOR that predicts the forward H-day return of each name. We
do not care how well it sorts a leaderboard, we care about the dollars on the
trades we actually take. So:
  - train on realized forward return (the dollar outcome),
  - take a trade only when the predicted edge clears the round-trip cost hurdle
    (positive expected value),
  - measure everything in money: cumulative return, average realized EV per
    trade, win rate, all against SPY buy-and-hold.

Two constructions, both walk-forward (train on prior years only):
  - L/S: long the highest predicted-return quantile, short the lowest, neutral.
  - EV-directional: hold only the names whose predicted return beats the cost
    hurdle (an explicit positive-EV filter).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrading import config
from qtrading import fnspid
from qtrading import panel as pan


def _reg(model):
    from sklearn.ensemble import (HistGradientBoostingRegressor,
                                  RandomForestRegressor)
    if model == "hgb":
        return HistGradientBoostingRegressor(
            max_depth=4, learning_rate=0.05, max_iter=300,
            l2_regularization=1.0, random_state=42)
    if model == "rf":
        return RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=30,
            random_state=42, n_jobs=-1)
    raise ValueError(model)


def _spy_year(spy, year):
    if spy is None or spy.empty:
        return None
    s = spy.loc[(spy.index >= f"{year}-01-01") & (spy.index <= f"{year}-12-31"), "Close"]
    return float(s.iloc[-1] / s.iloc[0] - 1) * 100 if len(s) > 1 else None


def _ev_year(df, horizon, quantile, cost_bps):
    """Return (ls_pct, dir_pct, n_dir_trades, realized EV/trade list) for a year."""
    df = df.dropna(subset=["fwd_ret", "pred"])
    if df.empty:
        return 0.0, 0.0, 0, []
    dates = np.sort(df["date"].unique())[::horizon]
    rt_cost = 2 * cost_bps / 100.0  # round-trip cost in percent
    ls_cum, dir_cum, ev_trades = 1.0, 1.0, []
    for d in dates:
        snap = df[df["date"] == d]
        if len(snap) < 6:
            continue
        k = max(1, int(quantile * len(snap)))
        s = snap.sort_values("pred")
        ls = 0.5 * s.tail(k)["fwd_ret"].mean() - 0.5 * s.head(k)["fwd_ret"].mean() - rt_cost
        ls_cum *= (1 + ls / 100.0)
        # EV-directional: only names whose predicted return beats the cost hurdle
        picks = snap[snap["pred"] > rt_cost]
        if len(picks):
            realized = picks["fwd_ret"].to_numpy() - rt_cost
            dir_cum *= (1 + realized.mean() / 100.0)
            ev_trades.extend(realized.tolist())
    return (ls_cum - 1) * 100, (dir_cum - 1) * 100, len(ev_trades), ev_trades


def run(tickers=None, start_year=2014, end_year=2023, horizon=10, quantile=0.2,
        cost_bps=10, model="hgb", train_step=2, train_min=4000, verbose=True):
    tickers = tickers or config.DEFAULT_UNIVERSE
    tickers = [t for t in tickers if fnspid.has_prices(t)]
    print(f"EV strategy | model={model} regressor | {len(tickers)} tickers | "
          f"horizon {horizon}d | cost {cost_bps}bps")
    panel = pan.build_panel(tickers, horizon=horizon, verbose=verbose)
    if panel.empty:
        print("Empty panel.")
        return
    feats = pan.FEATURES
    panel = panel.dropna(subset=feats)
    spy = fnspid.load_prices("SPY")

    ls_cum, dir_cum, spy_cum = 1.0, 1.0, 1.0
    all_ev = []
    rows = []
    for year in range(start_year, end_year + 1):
        ys = pd.Timestamp(f"{year}-01-01")
        ye = pd.Timestamp(f"{year}-12-31")
        tr = panel[panel["date"] < ys].dropna(subset=["fwd_ret"])
        if train_step > 1:
            tr = tr.iloc[::train_step]
        te = panel[(panel["date"] >= ys) & (panel["date"] <= ye)]
        if len(tr) < train_min or len(te) < 50:
            continue
        m = _reg(model)
        m.fit(tr[feats], tr["fwd_ret"])
        te = te.assign(pred=m.predict(te[feats]))
        ls, dr, n, evs = _ev_year(te, horizon, quantile, cost_bps)
        sp = _spy_year(spy, year)
        ls_cum *= (1 + ls / 100.0)
        dir_cum *= (1 + dr / 100.0)
        if sp is not None:
            spy_cum *= (1 + sp / 100.0)
        all_ev.extend(evs)
        rows.append((year, ls, dr, sp, n, np.mean(evs) if evs else 0.0))

    if not rows:
        print("Not enough data.")
        return

    print(f"\n{'year':>4} {'L/S%':>7} {'EVdir%':>7} {'SPY%':>7} "
          f"{'trades':>6} {'EV/trade':>8}")
    for year, ls, dr, sp, n, ev in rows:
        sps = f"{sp:+6.1f}" if sp is not None else "   n/a"
        print(f"{year:>4} {ls:>+6.1f} {dr:>+6.1f} {sps:>7} {n:>6} {ev:>+7.2f}%")

    yrs = len(rows)
    ev_all = np.array(all_ev)
    print("\n" + "=" * 60)
    print(f"Cumulative 100e -> L/S {ls_cum * 100:.0f}e   "
          f"EV-directional {dir_cum * 100:.0f}e   SPY {spy_cum * 100:.0f}e")
    if len(ev_all):
        winr = (ev_all > 0).mean() * 100
        print(f"EV-directional: {len(ev_all)} trades, "
              f"mean EV/trade {ev_all.mean():+.2f}% (after cost), win-rate {winr:.0f}%")
    print("The number that matters is dollars vs SPY, and EV/trade after cost.")


def _maxdd(curve):
    peak, mdd = -1e18, 0.0
    for v in curve:
        peak = max(peak, v)
        mdd = min(mdd, v / peak - 1)
    return mdd * 100


def run_oos(tickers=None, train_end_year=2021, test_start=2022, test_end=2026,
            horizon=10, quantile=0.2, cost_bps=15, model="hgb", train_step=2,
            stake=100.0, verbose=True, source="unified", adjusted=True):
    """
    LOCKED single-train out-of-sample test. Train once on everything up to and
    including train_end_year, then test untouched on test_start..test_end. No
    per-year refitting, no config search inside. cost_bps is per side; round trip
    is 2x. Defaults are Task 0 OOS: train <= 2021, test 2022-2026.
    """
    tickers = tickers or config.DEFAULT_UNIVERSE
    if source == "unified":
        try:
            from qtrading import unified_prices as up
            # Keep tickers that have any data via the unified loader.
            kept = []
            for t in tickers:
                df = up.load(t, adjusted=adjusted)
                if not df.empty and len(df) >= 130:
                    kept.append(t)
            tickers = kept
        except ImportError:
            tickers = [t for t in tickers if fnspid.has_prices(t)]
    else:
        tickers = [t for t in tickers if fnspid.has_prices(t)]
    rt = 2 * cost_bps / 100.0
    print(f"LOCKED OOS | {model} regressor | {len(tickers)} tickers | "
          f"horizon {horizon}d | round-trip cost {rt:.2f}%")
    print(f"Train <= {train_end_year}, test {test_start}-{test_end} (untouched).")
    print(f"source={source}, adjusted={adjusted}")

    panel = pan.build_panel(tickers, horizon=horizon, verbose=verbose,
                            source=source, adjusted=adjusted)
    if panel.empty:
        print("Empty panel.")
        return
    feats = pan.FEATURES
    panel = panel.dropna(subset=feats)
    if source == "unified":
        try:
            from qtrading import unified_prices as up
            spy = up.load("SPY", adjusted=adjusted)
        except Exception:
            spy = fnspid.load_prices("SPY")
    else:
        spy = fnspid.load_prices("SPY")

    cut = pd.Timestamp(f"{train_end_year}-12-31")
    ts, tend = pd.Timestamp(f"{test_start}-01-01"), pd.Timestamp(f"{test_end}-12-31")
    tr = panel[panel["date"] <= cut].dropna(subset=["fwd_ret"])
    if train_step > 1:
        tr = tr.iloc[::train_step]
    te = panel[(panel["date"] >= ts) & (panel["date"] <= tend)]
    if len(tr) < 2000 or len(te) < 50:
        print(f"Insufficient data (train {len(tr)}, test {len(te)}).")
        return

    m = _reg(model)
    m.fit(tr[feats], tr["fwd_ret"])
    te = te.assign(pred=m.predict(te[feats])).dropna(subset=["fwd_ret", "pred"])

    dates = np.sort(te["date"].unique())[::horizon]
    eq, curve, ev_trades, year_mult, pos = 1.0, [], [], {}, []
    for d in dates:
        snap = te[te["date"] == d]
        picks = snap[snap["pred"] > rt]
        if len(picks):
            realized = picks["fwd_ret"].to_numpy() - rt
            r = realized.mean() / 100.0
            ev_trades.extend(realized.tolist())
            pos.append(len(picks))
        else:
            r = 0.0
            pos.append(0)
        eq *= (1 + r)
        curve.append(eq)
        y = pd.Timestamp(d).year
        year_mult[y] = year_mult.get(y, 1.0) * (1 + r)

    total = (eq - 1) * 100
    mdd = _maxdd(curve)
    ev = np.asarray(ev_trades)
    years = test_end - test_start + 1
    entries_per_week = len(ev) / (years * 52) if years else 0
    avg_pos = float(np.mean(pos)) if pos else 0

    spy_ret = None
    if spy is not None and not spy.empty:
        s = spy.loc[(spy.index >= ts) & (spy.index <= tend), "Close"]
        if len(s) > 1:
            spy_ret = float(s.iloc[-1] / s.iloc[0] - 1) * 100

    print(f"\n{'year':>4} {'EV-dir%':>8} {'SPY%':>8}")
    for y in sorted(year_mult):
        yr = (year_mult[y] - 1) * 100
        sp = None
        if spy is not None and not spy.empty:
            ss = spy.loc[(spy.index >= f"{y}-01-01") & (spy.index <= f"{y}-12-31"), "Close"]
            sp = float(ss.iloc[-1] / ss.iloc[0] - 1) * 100 if len(ss) > 1 else None
        print(f"{y:>4} {yr:>+7.1f} {(f'{sp:+7.1f}' if sp is not None else '    n/a'):>8}")

    print("\n" + "=" * 60)
    print(f"EV-directional total {total:+.1f}%  ({stake:.0f}e -> {stake*eq:.0f}e)   "
          f"SPY {spy_ret:+.1f}%" if spy_ret is not None else
          f"EV-directional total {total:+.1f}%")
    if len(ev):
        print(f"trades {len(ev)}, mean EV/trade {ev.mean():+.2f}% (after cost), "
              f"win-rate {(ev > 0).mean()*100:.0f}%")
    print(f"max drawdown {mdd:.1f}%   ~{entries_per_week:.1f} position-entries/week"
          f"   avg {avg_pos:.0f} names held/rebalance")


if __name__ == "__main__":
    run()

