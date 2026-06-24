"""Task 0 (NEXT_STEPS.md): clean OOS evaluation of the RF model.

Train <= 2021-12-31, test untouched on 2022-2026. Uses unified_prices which
is yfinance-first (full timeline back to 1980 for liquid US equities) and
falls back to FNSPID only for delisted names.

Run as: python run_oos_eval.py [horizon]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from qtrading import config
from qtrading import model_registry as mr


def main(horizon: int = 5, cutoff: str = "2021-12-31",
         feature_set: str = "technical",
         tickers: list[str] | None = None) -> dict:
    if tickers is None:
        tickers = config.DEFAULT_UNIVERSE
    print(f"\n=== OOS EVAL ===")
    print(f"  tickers        : {len(tickers)}")
    print(f"  horizon (days) : {horizon}")
    print(f"  feature_set    : {feature_set}")
    print(f"  cutoff         : <= {cutoff}  (train)")
    print(f"  test window    : > {cutoff}  (untouched)\n")

    res = mr.evaluate_oos(
        name=f"oos_rf_h{horizon}_{feature_set}",
        tickers=tickers, horizon=horizon,
        feature_set=feature_set, cutoff=cutoff,
        adjusted=True, target_signal_rate=0.10,
    )
    print("\n=== SUMMARY ===")
    print(f"  n_train / n_test    : {res['n_train']} / {res['n_test']}")
    print(f"  train / test pos%   : "
          f"{res['train_base_rate']*100:.1f}% / "
          f"{res['test_base_rate']*100:.1f}%")
    print(f"  operating threshold : {res['threshold']:.3f}")
    print(f"  ROC-AUC (OOS)       : {res['auc']:.3f}")
    outdir = config.PROJECT_ROOT / "data"
    outdir.mkdir(exist_ok=True)
    outf = outdir / f"oos_eval_h{horizon}_{feature_set}.json"
    # Convert numpy types to plain python for JSON.
    def _clean(o):
        if isinstance(o, dict): return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list): return [_clean(x) for x in o]
        if hasattr(o, "item"): return _clean(o.item())
        return o
    Path(outf).write_text(json.dumps(_clean(res), indent=2, default=str))
    print(f"\n  -> wrote {outf}")
    return res


if __name__ == "__main__":
    h = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    feature_set = sys.argv[2] if len(sys.argv) > 2 else "technical"
    main(horizon=h, feature_set=feature_set)
