"""
Phase 2: train an explainable Random Forest on trades_log.csv.

The point is not a black-box predictor but readable rules: which features matter,
and at what predicted-probability threshold the hit-rate becomes worth trading.
Handles the class imbalance you get from a hard +25% target with class_weight,
and works whether or not the news columns are populated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrading import config
from qtrading import features as feat

NUMERIC_NEWS = ["confident_word_count", "hesitant_word_count",
                "shock_events_mentioned", "news_volume_24h", "av_sentiment_score"]


def _prepare(df):
    df = df.copy()
    df = df.dropna(subset=["target_hit"])
    df = df[df["target_hit"].isin([0, 1, "0", "1"])]
    df["target_hit"] = df["target_hit"].astype(int)

    # Technical features must be present.
    tech = [c for c in feat.TECH_FEATURE_COLUMNS if c in df.columns]
    for c in tech:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=tech)

    # News numeric features: blank for non-news rows -> 0.
    for c in NUMERIC_NEWS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        else:
            df[c] = 0.0

    # Categoricals -> one-hot.
    cat = pd.DataFrame(index=df.index)
    if "asset_category" in df.columns:
        cat = pd.concat([cat, pd.get_dummies(df["asset_category"].fillna("unknown"),
                                             prefix="cat")], axis=1)
    if "news_sentiment" in df.columns:
        cat = pd.concat([cat, pd.get_dummies(df["news_sentiment"].fillna("none"),
                                             prefix="sent")], axis=1)

    X = pd.concat([df[tech + NUMERIC_NEWS], cat], axis=1)
    y = df["target_hit"].values
    return X, y


def run(verbose=True):
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import (classification_report, confusion_matrix,
                                      roc_auc_score)
        import joblib
    except Exception:
        print("scikit-learn / joblib not installed. Run: pip install -r requirements.txt")
        return None

    if not config.TRAINING_CSV.exists():
        print(f"No data yet at {config.TRAINING_CSV}. Generate some first "
              f"(e.g. python main.py backtest).")
        return None

    df = pd.read_csv(config.TRAINING_CSV)
    X, y = _prepare(df)

    n, pos = len(y), int(y.sum())
    if n < 50 or pos < 5 or pos == n:
        print(f"Not enough usable/balanced data to train "
              f"(rows={n}, target_hit=1: {pos}). Collect more first.")
        return None

    print(f"Training on {n} rows. Base hit-rate (target_hit=1): {pos/n:.1%}")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          random_state=42, stratify=y)

    model = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=20,
        class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr)

    proba = model.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)

    print("\n--- Test performance ---")
    print(classification_report(yte, pred, digits=3, zero_division=0))
    try:
        print(f"ROC-AUC: {roc_auc_score(yte, proba):.3f}")
    except ValueError:
        pass
    print("Confusion matrix [[TN FP][FN TP]]:")
    print(confusion_matrix(yte, pred))

    print("\n--- Top feature importances ---")
    imp = (pd.Series(model.feature_importances_, index=X.columns)
           .sort_values(ascending=False).head(15))
    for name, val in imp.items():
        print(f"  {name:24s} {val:.4f}")

    print("\n--- Hit-rate by model confidence threshold ---")
    print("  (only take a trade when predicted probability >= threshold)")
    base = yte.mean()
    print(f"  baseline (take everything): hit-rate {base:.1%}, "
          f"coverage {len(yte)} trades")
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
        mask = proba >= thr
        cov = int(mask.sum())
        if cov:
            hit = yte[mask].mean()
            print(f"  prob >= {thr:.1f}: hit-rate {hit:5.1%}, coverage {cov:4d} trades")
        else:
            print(f"  prob >= {thr:.1f}: no trades at this threshold")

    # Empirical readout the user asked for, if news features exist.
    if df.get("confident_word_count") is not None and df["confident_word_count"].notna().any():
        print("\n--- Empirical target-hit rate by confident_word_count ---")
        d = df.dropna(subset=["confident_word_count", "target_hit"]).copy()
        d["confident_word_count"] = pd.to_numeric(d["confident_word_count"], errors="coerce")
        d["target_hit"] = pd.to_numeric(d["target_hit"], errors="coerce")
        d = d.dropna(subset=["confident_word_count", "target_hit"])
        if len(d) > 20:
            try:
                d["bucket"] = pd.qcut(d["confident_word_count"], 4, duplicates="drop")
                tbl = d.groupby("bucket", observed=True)["target_hit"].agg(["mean", "count"])
                for b, r in tbl.iterrows():
                    print(f"  {str(b):24s} hit-rate {r['mean']:5.1%}  (n={int(r['count'])})")
            except ValueError:
                pass

    joblib.dump({"model": model, "columns": list(X.columns)}, config.MODEL_FILE)
    print(f"\nSaved model -> {config.MODEL_FILE}")
    return model


if __name__ == "__main__":
    run()
