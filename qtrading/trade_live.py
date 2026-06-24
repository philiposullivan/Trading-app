"""
Trade the model against freshly pulled live data (pull_data_for_test.py output).

The model is trained on FNSPID historical technical features (data that ends in
2023, so it has never seen the live 2025/2026 window). It is then applied to the
live prices to:
  1. backtest the part of the live window that already has known outcomes, with a
     single 100 euro pot, and
  2. list what it would BUY on the latest date (no outcome known yet).

Technical features only. The S&P regime score is deliberately left out (the live
SPY close was not populated, and we want a clean price-only read).

Run:  python trade_live.py
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

from qtrading import config
from qtrading import features as feat
from qtrading import fnspid

TICKERS = ["AAPL", "MSFT", "NVDA", "KO", "JNJ", "XOM"]
HORIZON = 5            # trading days
THRESHOLD = 0.55      # model probability needed to take a trade
TRAIN_MAXBARS = 4000  # cap FNSPID history per ticker (~16y) for speed


def _params():
    tp = round(getattr(config, "EVAL_TP_BASE", 2.5) * math.sqrt(HORIZON), 2)
    sl = round(getattr(config, "EVAL_SL_BASE", 2.0) * math.sqrt(HORIZON), 2)
    stake = getattr(config, "SIM_STAKE_EUR", 100.0)
    return tp, sl, stake


def build_training(tp, sl):
    cols = feat.TECH_FEATURE_COLUMNS
    X, y = [], []
    for t in TICKERS:
        df = fnspid.load_prices(t)
        if df.empty or len(df) < 80:
            continue
        if TRAIN_MAXBARS and len(df) > TRAIN_MAXBARS:
            df = df.tail(TRAIN_MAXBARS)
        di = feat.add_indicators(df)
        high = df["High"].to_numpy(float)
        low = df["Low"].to_numpy(float)
        close = df["Close"].to_numpy(float)
        fmat = di[cols].to_numpy(float)
        ret20 = di["ret_20d"].to_numpy(float)
        for i in range(50, len(df) - HORIZON - 1):
            if not np.isfinite(ret20[i]) or not np.all(np.isfinite(fmat[i])):
                continue
            lab = feat.label_from_arrays(high, low, close, i, tp, sl, HORIZON)
            if lab is None:
                continue
            X.append(fmat[i])
            y.append(lab["target_hit"])
    return np.asarray(X), np.asarray(y)


def load_live_raw():
    path = config.DATA_DIR / "live_prices_raw.csv"
    raw = pd.read_csv(path, header=[0, 1], index_col=0)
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


def _simulate(sig, threshold, stake):
    d = sig.sort_values("date").reset_index(drop=True)
    cash = stake
    busy = None
    trn = wins = 0
    for _, r in d.iterrows():
        if busy is not None and r["date"] <= busy:
            continue
        if r["prob"] >= threshold:
            cash *= (1 + r["pnl"] / 100.0)
            trn += 1
            wins += int(r["pnl"] > 0)
            busy = r["date"] + pd.tseries.offsets.BDay(int(r["days"]))
    return cash, trn, wins


def run():
    tp, sl, stake = _params()
    cols = feat.TECH_FEATURE_COLUMNS
    out = []

    def emit(s=""):
        print(s)
        out.append(s)

    emit("LIVE TRADE TEST  (model trained on FNSPID history, applied to live data)")
    emit(f"Horizon {HORIZON}d   target +{tp}%/-{sl}%   entry threshold {THRESHOLD}")
    emit(f"Tickers: {', '.join(TICKERS)}   (technical features only, no S&P score)")
    emit()

    Xtr, ytr = build_training(tp, sl)
    if len(Xtr) < 200 or len(np.unique(ytr)) < 2:
        emit("Not enough FNSPID training data found. Check config.FNSPID_DIR.")
        _save(out)
        return
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=25,
        class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr)
    emit(f"Trained on {len(Xtr)} FNSPID samples (base hit-rate {ytr.mean():.1%}).")

    raw = load_live_raw()
    emit(f"Live data: {raw.index.min().date()} -> {raw.index.max().date()} "
         f"({len(raw)} days).")
    last_date = raw.index.max()

    signals, latest = [], []
    for t in TICKERS:
        d = live_ohlcv(raw, t)
        if len(d) < 60:
            continue
        di = feat.add_indicators(d)
        high = d["High"].to_numpy(float)
        low = d["Low"].to_numpy(float)
        close = d["Close"].to_numpy(float)
        fmat = di[cols].to_numpy(float)
        ret20 = di["ret_20d"].to_numpy(float)
        dates = d.index
        for i in range(50, len(d)):
            if not np.isfinite(ret20[i]) or not np.all(np.isfinite(fmat[i])):
                continue
            prob = float(model.predict_proba(fmat[i].reshape(1, -1))[0, 1])
            lab = feat.label_from_arrays(high, low, close, i, tp, sl, HORIZON)
            if lab is not None:
                signals.append({"date": dates[i], "ticker": t, "prob": prob,
                                "pnl": lab["final_pnl_percentage"],
                                "days": lab["days_to_exit"],
                                "hit": lab["target_hit"]})
            elif dates[i] == last_date:
                latest.append((t, prob, float(close[i])))

    sig = pd.DataFrame(signals)
    emit()
    emit("--- Backtest on the labeled live window (signals with a known outcome) ---")
    if sig.empty:
        emit("No labeled signals in the live window.")
    else:
        taken = sig[sig["prob"] >= THRESHOLD]
        emit(f"Eval samples: {len(sig)}   signals >= {THRESHOLD}: {len(taken)}")
        if len(taken):
            pot, trn, wins = _simulate(sig, THRESHOLD, stake)
            emit(f"  hit-rate {taken['hit'].mean():.1%}, "
                 f"avg pnl/trade {taken['pnl'].mean():+.2f}%, "
                 f"win-rate {(wins / trn * 100) if trn else 0:.0f}%")
            emit(f"  100 euro single pot -> {pot:.2f}e over {trn} "
                 f"non-overlapping trades")
        else:
            emit("  no signals cleared the threshold in the labeled window.")

    emit()
    emit(f"--- What it would BUY on the latest date ({last_date.date()}) ---")
    picks = sorted([x for x in latest if x[1] >= THRESHOLD], key=lambda z: -z[1])
    if picks:
        for t, p, px in picks:
            emit(f"  BUY {t:5s} prob {p:.2f}   last close {px:.2f}")
    else:
        emit("  no ticker clears the threshold today (model says sit out).")

    emit()
    emit("NOTE: ~6 months of live data, 6 tickers, one short window. Illustrative,")
    emit("not proof. The latest-date picks have no known outcome yet.")
    _save(out)


def _save(lines):
    try:
        (config.DATA_DIR / "live_trade_report.txt").write_text(
            "\n".join(lines), encoding="utf-8")
    except Exception:
        pass


if __name__ == "__main__":
    run()
