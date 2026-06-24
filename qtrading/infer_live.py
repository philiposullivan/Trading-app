"""
Live inference: load a saved model and apply it to the freshly pulled data.
NO training happens here. Pick which model to use by name.

  python infer_live.py                 # uses tech_h5 over the last 90 days
  python infer_live.py techreg_h5 90   # choose model and lookback days

It builds EXACTLY the feature columns the chosen model was trained on (in order),
so there is never a schema mismatch. It prints a probability diagnostic, backtests
the labeled part of the window with a single 100 euro pot, and lists the picks on
the latest date using the model's own calibrated threshold.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from qtrading import config
from qtrading import features as feat
from qtrading import model_registry as mr

try:
    from qtrading import market_regime
except Exception:
    market_regime = None

TICKERS = ["AAPL", "MSFT", "NVDA", "KO", "JNJ", "XOM"]


def load_live_raw():
    raw = pd.read_csv(config.DATA_DIR / "live_prices_raw.csv",
                      header=[0, 1], index_col=0)
    raw.index = pd.to_datetime(raw.index, errors="coerce")
    return raw[~raw.index.isna()]


def live_ohlcv(raw, t):
    try:
        d = pd.DataFrame({
            "Open": raw[("Open", t)], "High": raw[("High", t)],
            "Low": raw[("Low", t)], "Close": raw[("Close", t)],
            "Volume": raw[("Volume", t)]})
    except KeyError:
        return pd.DataFrame()
    return d.apply(pd.to_numeric, errors="coerce").dropna()


def live_regime(raw):
    if market_regime is None:
        return None
    spy = None
    for key in [("Close", "SPY"), ("Adj Close", "SPY")]:
        if key in raw.columns:
            s = pd.to_numeric(raw[key], errors="coerce").dropna()
            if len(s) > 100:
                spy = s
                break
    if spy is None:
        return None
    out = pd.DataFrame(index=spy.index)
    out["spy_ret_30"] = spy.pct_change(30) * 100
    out["spy_ret_60"] = spy.pct_change(60) * 100
    out["spy_ret_100"] = spy.pct_change(100) * 100
    out["spy_above_ma30"] = (spy > spy.rolling(30).mean()).astype(int)
    out["spy_above_ma60"] = (spy > spy.rolling(60).mean()).astype(int)
    out["spy_above_ma100"] = (spy > spy.rolling(100).mean()).astype(int)
    out["spy_regime_score"] = out[["spy_above_ma30", "spy_above_ma60",
                                   "spy_above_ma100"]].sum(axis=1)
    return out


def _simulate(sig, threshold, stake):
    d = sig.sort_values("date").reset_index(drop=True)
    cash, busy, trn, wins = stake, None, 0, 0
    for _, r in d.iterrows():
        if busy is not None and r["date"] <= busy:
            continue
        if r["prob"] >= threshold:
            cash *= (1 + r["pnl"] / 100.0)
            trn += 1
            wins += int(r["pnl"] > 0)
            busy = r["date"] + pd.tseries.offsets.BDay(int(r["days"]))
    return cash, trn, wins


def run(model_name="tech_h5", lookback_days=90, stake=None):
    b = mr.load(model_name)
    model, cols, thr = b["model"], b["feature_columns"], b["threshold"]
    horizon, tp, sl = b["horizon"], b["tp_pct"], b["sl_pct"]
    use_reg = "regime" in b["feature_set"]
    stake = stake or getattr(config, "SIM_STAKE_EUR", 100.0)
    TECH = feat.TECH_FEATURE_COLUMNS
    rcols = list(market_regime.REGIME_FEATURE_COLUMNS) if (use_reg and market_regime) else []

    out = []

    def emit(s=""):
        print(s)
        out.append(s)

    emit(f"LIVE INFERENCE  model='{model_name}'  (loaded, NOT retrained)")
    emit(f"feature_set={b['feature_set']}  features={len(cols)}  horizon={horizon}d"
         f"  target +{tp}%/-{sl}%")
    emit(f"trained on {b['n_train']} samples, base {b['train_base_rate']:.1%}, "
         f"calibrated threshold {thr:.3f}")

    raw = load_live_raw()
    emit(f"live data {raw.index.min().date()} -> {raw.index.max().date()} "
         f"({len(raw)} days), lookback {lookback_days}")
    reg = live_regime(raw) if use_reg else None
    if use_reg and reg is None:
        emit("WARNING: live SPY not usable; regime features set to 0")

    last_date = raw.index.max()
    signals, latest, allprob = [], [], []
    for t in TICKERS:
        d = live_ohlcv(raw, t)
        if len(d) < 60:
            continue
        di = feat.add_indicators(d)
        tmat = di[TECH].to_numpy(float)
        ret20 = di["ret_20d"].to_numpy(float)
        high = d["High"].to_numpy(float)
        low = d["Low"].to_numpy(float)
        close = d["Close"].to_numpy(float)
        dates = d.index
        rmat = None
        if use_reg:
            rmat = (reg.reindex(di.index, method="ffill")[rcols].to_numpy(float)
                    if reg is not None else np.zeros((len(d), len(rcols))))

        start = max(50, len(d) - lookback_days)
        rows, idxs = [], []
        for i in range(start, len(d)):
            if not np.isfinite(ret20[i]) or not np.all(np.isfinite(tmat[i])):
                continue
            row = list(tmat[i])
            if use_reg:
                rr = rmat[i] if np.all(np.isfinite(rmat[i])) else np.zeros(len(rcols))
                row += list(rr)
            rows.append(row)
            idxs.append(i)
        if not rows:
            continue
        # rows are already in `cols` order; predict on a plain array so the
        # model (fitted on arrays) does not warn about feature names.
        probs = model.predict_proba(np.asarray(rows, dtype=float))[:, 1]
        for k, i in enumerate(idxs):
            p = float(probs[k])
            allprob.append(p)
            if i + horizon < len(d):
                lab = feat.label_from_arrays(high, low, close, i, tp, sl, horizon)
                if lab is not None:
                    signals.append({"date": dates[i], "ticker": t, "prob": p,
                                    "pnl": lab["final_pnl_percentage"],
                                    "days": lab["days_to_exit"],
                                    "hit": lab["target_hit"]})
            elif dates[i] == last_date:
                latest.append((t, p, float(close[i])))

    allprob = np.asarray(allprob)
    emit()
    emit(f"--- Probability diagnostics (last {lookback_days} days) ---")
    if len(allprob):
        emit(f"  rows scored {len(allprob)}   max {allprob.max():.3f}   "
             f"mean {allprob.mean():.3f}   >= threshold: {int((allprob >= thr).sum())}")

    sig = pd.DataFrame(signals)
    emit()
    emit("--- Backtest on the labeled live window (100 euro single pot) ---")
    if sig.empty:
        emit("  no labeled signals")
    else:
        taken = sig[sig["prob"] >= thr]
        emit(f"  eval samples {len(sig)}   signals >= threshold: {len(taken)}")
        if len(taken):
            pot, trn, wins = _simulate(sig, thr, stake)
            emit(f"  hit-rate {taken['hit'].mean():.1%}   "
                 f"avg pnl/trade {taken['pnl'].mean():+.2f}%   "
                 f"win-rate {(wins / trn * 100) if trn else 0:.0f}%")
            emit(f"  100 euro pot -> {pot:.2f}e over {trn} non-overlapping trades")
        else:
            emit("  none cleared the threshold; the 5 highest-prob signals were:")
            for _, r in sig.sort_values("prob", ascending=False).head(5).iterrows():
                emit(f"    {r['date'].date()} {r['ticker']:5s} prob {r['prob']:.3f}"
                     f"  outcome {r['pnl']:+.2f}%")

    emit()
    emit(f"--- Picks on the latest date {last_date.date()} ---")
    picks = sorted([x for x in latest if x[1] >= thr], key=lambda z: -z[1])
    if picks:
        for t, p, px in picks:
            emit(f"  BUY {t:5s} prob {p:.3f}  close {px:.2f}")
    else:
        emit("  none clear the threshold today; highest-prob names:")
        for t, p, px in sorted(latest, key=lambda z: -z[1])[:5]:
            emit(f"    {t:5s} prob {p:.3f}")

    try:
        (config.DATA_DIR / "live_infer_report.txt").write_text(
            "\n".join(out), encoding="utf-8")
    except Exception:
        pass


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "tech_h5"
    lb = int(sys.argv[2]) if len(sys.argv) > 2 else 90
    run(name, lb)
