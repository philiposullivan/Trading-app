"""
Train and save the model registry. Run once (or whenever you want fresh models);
inference then just loads these, never retrains.

  python train_models.py

Produces models/<name>.joblib for each variant so you can switch between them.
"""

from __future__ import annotations

from qtrading import model_registry as mr

TICKERS = ["AAPL", "MSFT", "NVDA", "KO", "JNJ", "XOM"]

VARIANTS = [
    # name,        feature_set,            horizon
    ("tech_h5",    "technical",            5),
    ("tech_h10",   "technical",            10),
    ("techreg_h5", "technical+regime",     5),
]


def run():
    print(f"Training {len(VARIANTS)} models on {len(TICKERS)} tickers...\n")
    for name, fset, horizon in VARIANTS:
        try:
            b, path = mr.train_and_save(name, TICKERS, horizon, feature_set=fset)
            print(f"  {name:12s} {b['n_train']:6d} samples  "
                  f"base {b['train_base_rate']:.1%}  thr {b['threshold']:.3f}  "
                  f"{len(b['feature_columns'])} feats  -> {path.name}")
        except Exception as e:
            print(f"  {name:12s} FAILED: {e}")
    print(f"\nSaved to {mr.MODELS_DIR}. Models available: {mr.list_models()}")


if __name__ == "__main__":
    run()
