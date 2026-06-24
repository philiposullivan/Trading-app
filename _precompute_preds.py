"""Precompute test-set predictions (pred, prob) per horizon from the cached
feature panel, so variant sweeps are cheap. Train once per horizon on TRAIN only.
Saves data/_preds_h{H}.parquet with columns date,ticker,fwd_ret,pred,prob.
"""
import sys, time
import numpy as np, pandas as pd, pickle
import combined_oos as C

H = int(sys.argv[1])
t0 = time.time()
fp = pd.read_parquet("data/_feat_panel.parquet")
closes = pickle.load(open("data/_closes.pkl", "rb"))

# vectorized fwd_ret per ticker, aligned by (ticker,date)
parts = []
for tk, c in closes.items():
    arr = c.to_numpy(float)
    f = np.full(len(arr), np.nan)
    if len(arr) > H:
        f[:-H] = (arr[H:] / arr[:-H] - 1) * 100
    parts.append(pd.DataFrame({"ticker": tk, "date": c.index, "fwd_ret": f}))
fwd = pd.concat(parts, ignore_index=True)
p = fp.merge(fwd, on=["ticker", "date"], how="left")

lab = p.dropna(subset=["fwd_ret"])
hi = lab.groupby("date")["fwd_ret"].transform(lambda s: s.quantile(2 / 3))
p["top_tercile"] = np.nan
p.loc[lab.index, "top_tercile"] = (lab["fwd_ret"] >= hi).astype(float)

tr = p[p["date"] <= C.CUTOFF].dropna(subset=["fwd_ret"]).iloc[::2]
te = p[(p["date"] >= C.TEST_START) & (p["date"] <= C.TEST_END)].copy()

reg = C.hgb_reg().fit(tr[C.FEATURES], tr["fwd_ret"])
clf_tr = tr.dropna(subset=["top_tercile"])
clf = C.hgb_clf().fit(clf_tr[C.FEATURES], clf_tr["top_tercile"].astype(int))
tr_prob = clf.predict_proba(clf_tr[C.FEATURES])[:, 1]

te = te.assign(pred=reg.predict(te[C.FEATURES]),
               prob=clf.predict_proba(te[C.FEATURES])[:, 1])
te = te.dropna(subset=["fwd_ret", "pred", "prob"])
out = te[["date", "ticker", "fwd_ret", "pred", "prob"]].copy()
out.to_parquet(f"data/_preds_h{H}.parquet")
# save train-prob quantiles for thresholds
q = {qq: float(np.quantile(tr_prob, qq)) for qq in (0.80, 0.85, 0.90, 0.95)}
pickle.dump(q, open(f"data/_thr_h{H}.pkl", "wb"))
print(f"h={H}: test rows={len(out)}  thr={q}  secs={time.time()-t0:.1f}")
