"""
STEP 17 verification -- is the RF+regime result real edge or overfit concentration?

Three honest tests:
  A. BOOTSTRAP the annualized Sharpe of each variant (resample rebalance returns)
     -> 90% CI. If the CI straddles SPY's Sharpe, the "edge" is noise.
  B. PARAMETER ROBUSTNESS: sweep the RF-filter quantile and the horizon. A real
     effect is stable; an overfit one swings wildly with small parameter changes.
  C. CONCENTRATION: how many distinct names carry the book, and how much of the
     total PnL comes from the single best name. High concentration = leverage in
     disguise, not breadth.

Reuses the self-contained pipeline in combined_oos.py (no broken imports).
Features are horizon-independent so they are built ONCE; fwd-return/target are
recomputed per horizon.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qtrading import combined_oos as C

RNG = np.random.default_rng(7)


def build_feature_panel(tickers):
    """Build the feature panel WITHOUT a horizon-specific target (built once)."""
    frames = []
    closes = {}
    for t in tickers:
        df = C.load_adj(t)
        if df.empty or len(df) < 130:
            continue
        di = C.per_ticker(df)
        closes[t] = df["Close"].astype(float)
        sub = pd.DataFrame({"date": df.index, "ticker": t})
        for col in C.TS_FEATURES:
            sub[col] = di[col].to_numpy(float) if col in di.columns else np.nan
        frames.append(sub)
    panel = pd.concat(frames, ignore_index=True).dropna(subset=C.TS_FEATURES)
    g = panel.groupby("date")
    panel["xs_ret5_rank"] = g["ret_5d"].rank(pct=True)
    panel["xs_ret20_rank"] = g["ret_20d"].rank(pct=True)
    panel["xs_ret60_rank"] = g["ret_60d"].rank(pct=True)
    panel["xs_vol_rank"] = g["volatility_20d"].rank(pct=True)
    panel["xs_volume_rank"] = g["volume_ratio"].rank(pct=True)
    panel["xs_rsi_rank"] = g["rsi_14"].rank(pct=True)
    panel["xs_ret5_excess"] = panel["ret_5d"] - g["ret_5d"].transform("mean")
    cnt = panel.groupby("date")["ticker"].transform("count")
    panel = panel[cnt >= 15].copy()
    return panel.dropna(subset=C.FEATURES), closes


def add_fwd(panel, closes, horizon):
    """Attach horizon-specific fwd_ret + top-tercile target to a feature panel."""
    p = panel.copy()
    fwd = np.full(len(p), np.nan)
    # map fwd return per ticker
    fr = {}
    for t, c in closes.items():
        arr = c.to_numpy(float)
        f = np.full(len(arr), np.nan)
        if len(arr) > horizon:
            f[:-horizon] = (arr[horizon:] / arr[:-horizon] - 1) * 100
        fr[t] = pd.Series(f, index=c.index)
    p["fwd_ret"] = [fr[t].get(d, np.nan) for t, d in zip(p["ticker"], p["date"])]
    lab = p.dropna(subset=["fwd_ret"])
    hi = lab.groupby("date")["fwd_ret"].transform(lambda s: s.quantile(2 / 3))
    p["top_tercile"] = np.nan
    p.loc[lab.index, "top_tercile"] = (lab["fwd_ret"] >= hi).astype(float)
    return p


def run_variants(panel, closes, horizon, rf_q=0.90, cost_bps=15, return_book=False):
    rt = 2 * cost_bps / 100.0
    tr = panel[panel["date"] <= C.CUTOFF].dropna(subset=["fwd_ret"]).iloc[::2]
    te = panel[(panel["date"] >= C.TEST_START) & (panel["date"] <= C.TEST_END)].copy()
    reg = C.hgb_reg().fit(tr[C.FEATURES], tr["fwd_ret"])
    clf_tr = tr.dropna(subset=["top_tercile"])
    clf = C.hgb_clf().fit(clf_tr[C.FEATURES], clf_tr["top_tercile"].astype(int))
    thr = float(np.quantile(clf.predict_proba(clf_tr[C.FEATURES])[:, 1], rf_q))
    te = te.assign(pred=reg.predict(te[C.FEATURES]),
                   prob=clf.predict_proba(te[C.FEATURES])[:, 1]
                   ).dropna(subset=["fwd_ret", "pred", "prob"])
    spy = C.load_adj("SPY")
    ma200 = spy["Close"].rolling(200).mean()
    dates = np.sort(te["date"].unique())[::horizon]

    res = {}
    books = {}
    for name, cfg in {"baseline_EV": (False, False), "RF_filter": (True, False),
                      "regime_gate": (False, True), "RF+regime": (True, True)}.items():
        rf, regime = cfg
        rets, names_pnl = [], {}
        for d in dates:
            d = pd.Timestamp(d)
            if regime and len(spy.loc[:d]) >= 200 and \
               spy.loc[:d, "Close"].iloc[-1] < ma200.loc[:d].iloc[-1]:
                rets.append(0.0)
                continue
            snap = te[te["date"] == d]
            picks = snap[snap["pred"] > rt]
            if rf:
                picks = picks[picks["prob"] >= thr]
            if len(picks):
                realized = picks["fwd_ret"].to_numpy() - rt
                rets.append(float(realized.mean()) / 100.0)
                for tk, rr in zip(picks["ticker"], realized):
                    names_pnl[tk] = names_pnl.get(tk, 0.0) + rr / len(picks)
            else:
                rets.append(0.0)
        res[name] = np.asarray(rets)
        books[name] = names_pnl
    return (res, books, thr) if return_book else (res, thr)


def ann_sharpe(r, horizon):
    if r.std(ddof=1) == 0:
        return 0.0
    return r.mean() / r.std(ddof=1) * np.sqrt(252 / horizon)


def boot_sharpe_ci(r, horizon, n=2000):
    if len(r) < 3:
        return (0.0, 0.0)
    s = np.array([ann_sharpe(r[RNG.integers(0, len(r), len(r))], horizon)
                  for _ in range(n)])
    return float(np.quantile(s, 0.05)), float(np.quantile(s, 0.95))


def main():
    print("Building feature panel once ...", flush=True)
    fpanel, closes = build_feature_panel(C.UNIVERSE)
    print(f"  feature rows={len(fpanel)}", flush=True)

    spy = C.load_adj("SPY")
    s = spy.loc[(spy.index >= C.TEST_START) & (spy.index <= C.TEST_END), "Close"]
    spy_daily = s.pct_change().dropna()
    spy_sharpe = spy_daily.mean() / spy_daily.std(ddof=1) * np.sqrt(252)
    print(f"\nSPY Sharpe (daily, ann.) = {spy_sharpe:.2f}\n")

    # ---- A. bootstrap Sharpe CI at the headline config (h=10, q=0.90) ----
    print("=" * 70)
    print("A. BOOTSTRAP 90% CI of annualized Sharpe (h=10, rf_q=0.90)")
    print("=" * 70)
    p10 = add_fwd(fpanel, closes, 10)
    res, thr = run_variants(p10, closes, 10)
    for name, r in res.items():
        lo, hi = boot_sharpe_ci(r, 10)
        sr = ann_sharpe(r, 10)
        flag = "  <- CI straddles SPY" if lo <= spy_sharpe <= hi else ""
        print(f"  {name:<13} Sharpe {sr:5.2f}  90% CI [{lo:5.2f}, {hi:5.2f}]"
              f"  n={len(r)}{flag}")

    # ---- B. parameter robustness ----------------------------------------
    print("\n" + "=" * 70)
    print("B. ROBUSTNESS: RF+regime across horizon x rf_quantile")
    print("=" * 70)
    print(f"{'horizon':>8}{'rf_q':>7}{'CAGR%':>9}{'Sharpe':>8}{'maxDD%':>9}{'avgPos':>8}")
    panels = {h: add_fwd(fpanel, closes, h) for h in (5, 10, 15)}
    for h in (5, 10, 15):
        for q in (0.80, 0.90, 0.95):
            res, books, thr = run_variants(panels[h], closes, h, rf_q=q,
                                            return_book=True)
            r = res["RF+regime"]
            m = C.metrics(r, horizon=h)
            avgpos = "-"
            print(f"{h:>8}{q:>7.2f}{m['cagr']:>+9.1f}{m['sharpe']:>8.2f}"
                  f"{m['maxdd']:>+9.1f}{'':>8}")

    # ---- C. concentration -----------------------------------------------
    print("\n" + "=" * 70)
    print("C. CONCENTRATION of the RF+regime book (h=10, q=0.90)")
    print("=" * 70)
    res, books, thr = run_variants(p10, closes, 10, rf_q=0.90, return_book=True)
    pnl = books["RF+regime"]
    tot = sum(pnl.values())
    top = sorted(pnl.items(), key=lambda kv: kv[1], reverse=True)
    print(f"  distinct names ever held : {len(pnl)}")
    print(f"  sum of per-name avg contributions (proxy) : {tot*100:+.1f}")
    print(f"  top 5 contributors:")
    for tk, v in top[:5]:
        print(f"    {tk:<6} {v*100:+.1f}  ({v/tot*100:4.1f}% of total)" if tot else f"    {tk}")
    # cost-sensitivity
    print("\n  Cost sensitivity (RF+regime, h=10, q=0.90):")
    for cb in (15, 25, 35):
        res2, _ = run_variants(p10, closes, 10, rf_q=0.90, cost_bps=cb)
        m = C.metrics(res2["RF+regime"], horizon=10)
        print(f"    {cb} bps/side -> CAGR {m['cagr']:+.1f}%  Sharpe {m['sharpe']:.2f}"
              f"  maxDD {m['maxdd']:+.1f}%")
    print("\nDone.")


if __name__ == "__main__":
    main()
