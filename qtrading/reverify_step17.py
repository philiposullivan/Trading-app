"""
Re-check the STEP 17 RF+regime result the user flagged: was dismissing it as
overfit actually correct? Two NEW tests it had not faced before.

  subperiod : does RF+regime beat SPY in BOTH halves of the OOS window
              (2022-2023 and 2024-2026)? Real edge is present in both; a lucky
              concentrated bull-run book wins one half and loses the other.
  seed S    : retrain the reg+clf with random_state=S and recompute the OOS
              RF+regime CAGR/Sharpe. Real signal lives in the FEATURES and is
              stable across seeds; a result driven by which few names a single
              random forest happened to pick will swing wildly with the seed.

Reuses the cached feature panel (data/_feat_panel.parquet) + closes so each
call fits the sandbox time limit. RF+regime config = horizon 10, rf_q 0.90,
0.30% round-trip, SPY 200d-MA regime gate (exactly STEP 17's headline cell).
"""
from __future__ import annotations
import sys, os
import numpy as np, pandas as pd, pickle
from qtrading import combined_oos as C

RT = 0.30
H = 10


def load_feat():
    fp = pd.read_parquet("data/_feat_panel.parquet")
    closes = pickle.load(open("data/_closes.pkl", "rb"))
    return fp, closes


def add_fwd(fp, closes, horizon=H):
    parts = []
    for tk, c in closes.items():
        arr = c.to_numpy(float)
        f = np.full(len(arr), np.nan)
        if len(arr) > horizon:
            f[:-horizon] = (arr[horizon:] / arr[:-horizon] - 1) * 100
        parts.append(pd.DataFrame({"ticker": tk, "date": c.index, "fwd_ret": f}))
    fwd = pd.concat(parts, ignore_index=True)
    p = fp.merge(fwd, on=["ticker", "date"], how="left")
    lab = p.dropna(subset=["fwd_ret"])
    hi = lab.groupby("date")["fwd_ret"].transform(lambda s: s.quantile(2 / 3))
    p["top_tercile"] = np.nan
    p.loc[lab.index, "top_tercile"] = (lab["fwd_ret"] >= hi).astype(float)
    return p


def train_predict(p, seed):
    from sklearn.ensemble import (HistGradientBoostingRegressor,
                                  HistGradientBoostingClassifier)
    tr = p[p["date"] <= C.CUTOFF].dropna(subset=["fwd_ret"]).iloc[::2]
    te = p[(p["date"] >= C.TEST_START) & (p["date"] <= C.TEST_END)].copy()
    reg = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05,
        max_iter=300, l2_regularization=1.0, random_state=seed).fit(
        tr[C.FEATURES], tr["fwd_ret"])
    clf_tr = tr.dropna(subset=["top_tercile"])
    clf = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05,
        max_iter=300, l2_regularization=1.0, random_state=seed).fit(
        clf_tr[C.FEATURES], clf_tr["top_tercile"].astype(int))
    thr = float(np.quantile(clf.predict_proba(clf_tr[C.FEATURES])[:, 1], 0.90))
    te = te.assign(pred=reg.predict(te[C.FEATURES]),
                   prob=clf.predict_proba(te[C.FEATURES])[:, 1]
                   ).dropna(subset=["fwd_ret", "pred", "prob"])
    return te, thr


def rf_regime_returns(te, thr):
    spy = C.load_adj("SPY")
    ma200 = spy["Close"].rolling(200).mean()
    dates = np.sort(te["date"].unique())[::H]
    rets = {}
    for d in dates:
        d = pd.Timestamp(d)
        if len(spy.loc[:d]) >= 200 and spy.loc[:d, "Close"].iloc[-1] < ma200.loc[:d].iloc[-1]:
            rets[d] = 0.0
            continue
        snap = te[te["date"] == d]
        picks = snap[(snap["pred"] > RT) & (snap["prob"] >= thr)]
        rets[d] = float((picks["fwd_ret"].to_numpy() - RT).mean()) / 100.0 if len(picks) else 0.0
    return pd.Series(rets).sort_index()


def ann_sharpe(r):
    return r.mean() / r.std(ddof=1) * np.sqrt(252 / H) if r.std(ddof=1) > 0 else 0.0


def total(r):
    return (np.prod(1 + r.to_numpy()) - 1) * 100


def spy_window(a, b):
    s = C.load_adj("SPY")["Close"]
    s = s[(s.index >= a) & (s.index <= b)]
    return (s.iloc[-1] / s.iloc[0] - 1) * 100 if len(s) > 1 else np.nan


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "subperiod"
    fp, closes = load_feat()
    p = add_fwd(fp, closes)

    if mode == "subperiod":
        te, thr = train_predict(p, 42)
        r = rf_regime_returns(te, thr)
        print("=" * 64)
        print("STEP 17 RF+regime -- SUB-PERIOD STABILITY (seed 42)")
        print("=" * 64)
        for label, a, b in [("2022-2023 (first half)", "2022-01-01", "2023-12-31"),
                            ("2024-2026 (second half)", "2024-01-01", "2026-12-31"),
                            ("full 2022-2026", "2022-01-01", "2026-12-31")]:
            seg = r[(r.index >= a) & (r.index <= b)]
            print(f"  {label:<24} book {total(seg):+7.1f}%  Sharpe {ann_sharpe(seg):+.2f}"
                  f"   SPY {spy_window(pd.Timestamp(a), pd.Timestamp(b)):+7.1f}%")
        print("\n  Read: a real edge beats SPY in BOTH halves. A concentrated bull")
        print("  book wins the up years and gives it back in the bear/flat years.")

    elif mode == "seed":
        seed = int(sys.argv[2])
        te, thr = train_predict(p, seed)
        r = rf_regime_returns(te, thr)
        cagr = (np.prod(1 + r.to_numpy()) ** (252 / H / len(r)) - 1) * 100
        line = f"{seed},{total(r):.1f},{cagr:.1f},{ann_sharpe(r):.2f}"
        with open("data/_seed_results.csv", "a") as f:
            f.write(line + "\n")
        print(f"seed {seed}: total {total(r):+.1f}%  CAGR {cagr:+.1f}%  Sharpe {ann_sharpe(r):+.2f}")


if __name__ == "__main__":
    main()
