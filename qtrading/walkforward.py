"""
Walk-forward backtest with a benchmark and transaction costs.

This is the honest test. For each year in the range it trains a model on ALL
prior data only, tests on that year, applies a round-trip transaction cost to
every trade, and compares the result to simply buying and holding SPY for the
same year. It then reports per-year and cumulative figures and how often the
strategy actually beat the market.

Technical features only (no regime, no news), one short position never taken --
this is the long-only edge, measured properly across many years and tickers.

  python walkforward.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrading import config
from qtrading import features as feat
from qtrading import fnspid
from qtrading import evaluate


def _simulate_cost(test, threshold, stake, pnl_col, days_col, cost_frac):
    """Single pot for one year, one position at a time, cost charged per trade."""
    d = test.sort_values("date")
    dates = d["date"].to_numpy()
    pnl = d[pnl_col].to_numpy()
    days = d[days_col].to_numpy().astype(int)
    prob = d["prob"].to_numpy()
    cash, busy, trn, wins = stake, None, 0, 0
    for k in range(len(dates)):
        if busy is not None and dates[k] <= busy:
            continue
        if prob[k] >= threshold:
            net = pnl[k] / 100.0 - cost_frac
            cash *= (1 + net)
            trn += 1
            wins += int(net > 0)
            busy = dates[k] + np.timedelta64(int(np.ceil(days[k] * 1.4)), "D")
    return cash, trn, wins


def _spy_year_return(spy, year):
    if spy is None or spy.empty:
        return None
    s = spy.loc[(spy.index >= f"{year}-01-01") & (spy.index <= f"{year}-12-31"), "Close"]
    if len(s) < 2:
        return None
    return float(s.iloc[-1] / s.iloc[0] - 1) * 100


def run(tickers=None, start_year=2012, end_year=2023, horizon=5, cost_bps=10,
        signal_rate=0.10, step=1, train_min_rows=3000, verbose=True):
    from sklearn.ensemble import RandomForestClassifier

    tickers = tickers or config.DEFAULT_UNIVERSE
    tickers = [t for t in tickers if fnspid.has_prices(t)]
    if not tickers:
        print("No tickers from the universe found in FNSPID. Check FNSPID_DIR.")
        return
    specs = evaluate.horizon_specs([horizon])
    h, tp, sl = specs[0]
    cost_frac = cost_bps / 10000.0

    print(f"Walk-forward: {len(tickers)} tickers, horizon {h}d (+{tp}%/-{sl}%), "
          f"cost {cost_bps}bps/trade, signal rate {signal_rate:.0%}")
    print(f"Train on all data before each test year. Benchmark: SPY buy-and-hold.\n")

    data = evaluate.build(tickers, specs, step=step, with_regime=False,
                          verbose=False)
    fc = [c for c in feat.TECH_FEATURE_COLUMNS if c in data.columns]
    data = data.dropna(subset=fc)
    yc, pnlc, daysc = f"target_{h}", f"pnl_{h}", f"days_{h}"
    data = data.dropna(subset=[yc, pnlc, daysc])
    spy = fnspid.load_prices("SPY")

    rows = []
    strat_cum, bench_cum = 100.0, 100.0
    tot_trades = tot_wins = 0
    for year in range(start_year, end_year + 1):
        ys = pd.Timestamp(f"{year}-01-01")
        ye = pd.Timestamp(f"{year}-12-31")
        train = data[data["date"] < ys]
        test = data[(data["date"] >= ys) & (data["date"] <= ye)]
        if len(train) < train_min_rows or len(test) < 30 or train[yc].nunique() < 2:
            continue
        model = RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=25,
            class_weight="balanced", random_state=42, n_jobs=-1)
        model.fit(train[fc], train[yc].astype(int))
        thr = float(np.quantile(model.predict_proba(train[fc])[:, 1], 1 - signal_rate))
        proba = model.predict_proba(test[fc])[:, 1]
        t2 = test.assign(prob=proba)
        pot, trn, wins = _simulate_cost(t2, thr, 100.0, pnlc, daysc, cost_frac)
        strat_ret = pot - 100.0
        bench_ret = _spy_year_return(spy, year)
        strat_cum *= pot / 100.0
        if bench_ret is not None:
            bench_cum *= (1 + bench_ret / 100.0)
        tot_trades += trn
        tot_wins += wins
        rows.append((year, trn, strat_ret, bench_ret,
                     (wins / trn * 100) if trn else 0.0))

    if not rows:
        print("Not enough data for any test year.")
        return

    print(f"{'year':>4} {'trades':>6} {'strategy':>9} {'SPY B&H':>8} "
          f"{'beat?':>5} {'win%':>5}")
    beat = 0
    for year, trn, sret, bret, wr in rows:
        bstr = f"{bret:+6.1f}%" if bret is not None else "   n/a"
        win = bret is not None and sret > bret
        beat += int(win)
        print(f"{year:>4} {trn:>6} {sret:>+8.1f}% {bstr:>8} "
              f"{'yes' if win else 'no':>5} {wr:>4.0f}%")

    yrs = len(rows)
    cagr_s = (strat_cum / 100.0) ** (1 / yrs) * 100 - 100
    cagr_b = (bench_cum / 100.0) ** (1 / yrs) * 100 - 100
    print("\n" + "=" * 58)
    print(f"Years tested: {yrs}   total trades: {tot_trades}   "
          f"overall win-rate: {(tot_wins / tot_trades * 100) if tot_trades else 0:.0f}%")
    print(f"Strategy beat SPY in {beat}/{yrs} years.")
    print(f"100e compounded -> strategy {strat_cum:.0f}e (CAGR {cagr_s:+.1f}%), "
          f"SPY {bench_cum:.0f}e (CAGR {cagr_b:+.1f}%)")
    print("\nNote: strategy is single-pot, one position at a time, so it is in")
    print("the market only part of the time. SPY B&H is fully invested. If the")
    print("strategy CAGR is below SPY, you would have done better just holding.")


if __name__ == "__main__":
    run()
