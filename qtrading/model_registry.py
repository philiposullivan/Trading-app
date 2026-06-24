"""
Model registry: train once, save a frozen bundle, load it for inference.

A bundle is a dict saved with joblib that carries everything inference needs so
it never has to retrain or guess the schema:
  model, feature_columns (exact order), feature_set, horizon, tp_pct, sl_pct,
  tickers, train_base_rate, threshold (calibrated operating point), n_train,
  created.

Keep several bundles in models/ and switch between them by name instead of
mutating one model in place.
"""

from __future__ import annotations

import math
import datetime as dt

import numpy as np
import pandas as pd
import joblib

from qtrading import config
from qtrading import features as feat
from qtrading import fnspid

try:
    from qtrading import market_regime
except Exception:
    market_regime = None

MODELS_DIR = config.PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

TECH = feat.TECH_FEATURE_COLUMNS


def feature_columns(feature_set):
    cols = list(TECH)
    if feature_set == "technical+regime" and market_regime is not None:
        cols += list(market_regime.REGIME_FEATURE_COLUMNS)
    return cols


def build_dataset(tickers, horizon, tp, sl, feature_set, train_maxbars=None):
    use_reg = feature_set == "technical+regime" and market_regime is not None
    rcols = list(market_regime.REGIME_FEATURE_COLUMNS) if use_reg else []
    reg = market_regime.regime_frame() if use_reg else None
    X, y = [], []
    for t in tickers:
        df = fnspid.load_prices(t)
        if df.empty or len(df) < 80:
            continue
        if train_maxbars and len(df) > train_maxbars:
            df = df.tail(train_maxbars)
        di = feat.add_indicators(df)
        high = df["High"].to_numpy(float)
        low = df["Low"].to_numpy(float)
        close = df["Close"].to_numpy(float)
        tmat = di[TECH].to_numpy(float)
        ret20 = di["ret_20d"].to_numpy(float)
        rmat = None
        if use_reg and reg is not None and not reg.empty:
            rmat = reg.reindex(di.index, method="ffill")[rcols].to_numpy(float)
        for i in range(50, len(df) - horizon - 1):
            if not np.isfinite(ret20[i]) or not np.all(np.isfinite(tmat[i])):
                continue
            if rmat is not None and not np.all(np.isfinite(rmat[i])):
                continue
            lab = feat.label_from_arrays(high, low, close, i, tp, sl, horizon)
            if lab is None:
                continue
            feats = list(tmat[i]) + (list(rmat[i]) if rmat is not None else [])
            X.append(feats)
            y.append(lab["target_hit"])
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def build_dataset_oos(tickers, horizon, tp, sl, feature_set,
                      cutoff="2021-12-31", start=None, adjusted=True):
    """OOS-aware dataset builder using unified_prices (yfinance-first).

    Returns (X_train, y_train, X_test, y_test, dates_train, dates_test) where
    Train = bars with date <= cutoff, Test = bars with date > cutoff. The same
    `label_from_arrays` is applied; the cutoff splits the labelled samples.

    This is the Task 0 (NEXT_STEPS.md) clean OOS split: train on everything
    up to a single cutoff (default 2021-12-31), test untouched on 2022-2026.
    """
    try:
        from qtrading import unified_prices as up
    except ImportError as e:
        raise RuntimeError(f"unified_prices not available: {e}")

    use_reg = feature_set == "technical+regime" and market_regime is not None
    rcols = list(market_regime.REGIME_FEATURE_COLUMNS) if use_reg else []
    reg = market_regime.regime_frame() if use_reg else None
    Xtr, ytr, dtr = [], [], []
    Xte, yte, dte = [], [], []
    cut_ts = pd.Timestamp(cutoff)
    start_ts = pd.Timestamp(start) if start else None
    for t in tickers:
        df = up.load(t, adjusted=adjusted, start=start)
        if df.empty or len(df) < 80:
            continue
        di = feat.add_indicators(df)
        high = df["High"].to_numpy(float)
        low = df["Low"].to_numpy(float)
        close = df["Close"].to_numpy(float)
        tmat = di[TECH].to_numpy(float)
        ret20 = di["ret_20d"].to_numpy(float)
        dates = di.index.to_numpy()
        rmat = None
        if use_reg and reg is not None and not reg.empty:
            rmat = reg.reindex(di.index, method="ffill")[rcols].to_numpy(float)
        for i in range(50, len(df) - horizon - 1):
            if not np.isfinite(ret20[i]) or not np.all(np.isfinite(tmat[i])):
                continue
            if rmat is not None and not np.all(np.isfinite(rmat[i])):
                continue
            lab = feat.label_from_arrays(high, low, close, i, tp, sl, horizon)
            if lab is None:
                continue
            feats = list(tmat[i]) + (list(rmat[i]) if rmat is not None else [])
            di_ts = dates[i]
            if di_ts <= cut_ts:
                Xtr.append(feats); ytr.append(lab["target_hit"]); dtr.append(di_ts)
            else:
                Xte.append(feats); yte.append(lab["target_hit"]); dte.append(di_ts)
    return (np.asarray(Xtr, dtype=float), np.asarray(ytr, dtype=int),
            np.asarray(Xte, dtype=float), np.asarray(yte, dtype=int),
            np.asarray(dtr, dtype="datetime64[ns]"),
            np.asarray(dte, dtype="datetime64[ns]"))


def evaluate_oos(name, tickers, horizon, feature_set="technical",
                 cutoff="2021-12-31", start=None, adjusted=True,
                 target_signal_rate=0.10):
    """Train on data <= cutoff, evaluate on data > cutoff. Returns metrics dict.

    This is the Task 0 deliverable: a CLEAN OOS test of the RF model on a
    truly-unseen 2022-2026 test window. No refit inside the test window.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (classification_report, confusion_matrix,
                                  roc_auc_score)

    tp = round(config.EVAL_TP_BASE * math.sqrt(horizon), 2)
    sl = round(config.EVAL_SL_BASE * math.sqrt(horizon), 2)
    cols = feature_columns(feature_set)
    Xtr, ytr, Xte, yte, dtr, dte = build_dataset_oos(
        tickers, horizon, tp, sl, feature_set, cutoff=cutoff, start=start,
        adjusted=adjusted)
    if len(Xtr) < 200 or len(np.unique(ytr)) < 2:
        raise RuntimeError(f"insufficient/unbalanced train (n={len(Xtr)})")
    if len(Xte) < 50:
        raise RuntimeError(f"insufficient test (n={len(Xte)})")
    print(f"[{name}] train={len(Xtr)} ({(ytr.mean()*100):.1f}% pos, "
          f"date range {pd.Timestamp(dtr.min()).date()}..{pd.Timestamp(dtr.max()).date()})")
    print(f"[{name}] test ={len(Xte)} ({(yte.mean()*100):.1f}% pos, "
          f"date range {pd.Timestamp(dte.min()).date()}..{pd.Timestamp(dte.max()).date()})")

    model = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=25,
        class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr)

    # Calibrate threshold on TRAIN data only (no leakage from test).
    p_train = model.predict_proba(Xtr)[:, 1]
    thr = float(np.quantile(p_train, 1 - target_signal_rate))
    p_test = model.predict_proba(Xte)[:, 1]
    pred = (p_test >= thr).astype(int)

    print(f"\n--- {name} OOS test (cutoff={cutoff}, thr={thr:.3f}) ---")
    print(classification_report(yte, pred, digits=3, zero_division=0))
    try:
        auc = float(roc_auc_score(yte, p_test))
        print(f"ROC-AUC: {auc:.3f}")
    except ValueError:
        auc = float("nan")
    print("Confusion matrix [[TN FP][FN TP]]:")
    print(confusion_matrix(yte, pred))

    print("\n--- Hit-rate by model confidence threshold (OOS) ---")
    base = yte.mean()
    print(f"  baseline (take everything): hit-rate {base:.1%}, "
          f"coverage {len(yte)} trades")
    by_thr = []
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        mask = p_test >= t
        cov = int(mask.sum())
        if cov:
            hit = float(yte[mask].mean())
            print(f"  prob >= {t:.1f}: hit-rate {hit:5.1%}, coverage {cov:4d} trades")
            by_thr.append((t, hit, cov))
        else:
            print(f"  prob >= {t:.1f}: no trades at this threshold")

    print("\n--- Top feature importances (fit on TRAIN only) ---")
    imp = (pd.Series(model.feature_importances_, index=cols)
           .sort_values(ascending=False).head(15))
    for n_, v in imp.items():
        print(f"  {n_:24s} {v:.4f}")

    return {
        "name": name, "horizon": horizon, "feature_set": feature_set,
        "cutoff": cutoff, "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
        "train_base_rate": float(ytr.mean()), "test_base_rate": float(yte.mean()),
        "threshold": thr, "auc": auc,
        "class_report": classification_report(yte, pred, digits=3,
                                              zero_division=0, output_dict=True),
        "by_threshold": by_thr,
        "feature_importances": imp.to_dict(),
    }


def train_and_save(name, tickers, horizon, feature_set="technical",
                   target_signal_rate=0.10, train_maxbars=4000):
    from sklearn.ensemble import RandomForestClassifier

    tp = round(config.EVAL_TP_BASE * math.sqrt(horizon), 2)
    sl = round(config.EVAL_SL_BASE * math.sqrt(horizon), 2)
    cols = feature_columns(feature_set)
    X, y = build_dataset(tickers, horizon, tp, sl, feature_set, train_maxbars)
    if len(X) < 200 or len(np.unique(y)) < 2:
        raise RuntimeError(f"insufficient/unbalanced data (n={len(X)})")

    model = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=25,
        class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(X, y)

    # Calibrate the operating threshold to the model's own score distribution so
    # roughly the top `target_signal_rate` of days fire. This is what stops the
    # "a fixed 0.55 never triggers" problem.
    p = model.predict_proba(X)[:, 1]
    thr = float(np.quantile(p, 1 - target_signal_rate))

    bundle = {
        "name": name, "model": model, "feature_columns": cols,
        "feature_set": feature_set, "horizon": horizon, "tp_pct": tp,
        "sl_pct": sl, "tickers": list(tickers),
        "train_base_rate": float(y.mean()), "threshold": round(thr, 4),
        "target_signal_rate": target_signal_rate, "n_train": int(len(X)),
        "created": dt.datetime.now().isoformat(timespec="seconds"),
    }
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(bundle, path)
    return bundle, path


def load(name):
    return joblib.load(MODELS_DIR / f"{name}.joblib")


def list_models():
    return sorted(p.stem for p in MODELS_DIR.glob("*.joblib"))
