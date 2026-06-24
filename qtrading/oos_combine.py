"""
oos_combine.py -- STEP 32: out-of-sample test of the REAL product (3-book combine)
on 2024-2026, which is unseen by every book's construction.

Equity book here is the deployable unified-universe composite (the live_signal
logic) so it extends past 2023 to the present. VRP and neutral-PEAD already reach
2026. Combine inverse-vol on the OOS window and gate; compare to the 2009-2023
in-sample combine.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from qtrading import gate

UNI = Path("data/unified")


def load_adj(t):
    p = UNI / f"{t}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col="Date", parse_dates=True).sort_index()
    return df


def equity_unified_book(top_n=15, cost_bps=10):
    names = [p.stem for p in UNI.glob("*.csv") if p.stem not in ("_meta", "SPY")]
    adj, opn, craw = {}, {}, {}
    for t in names:
        d = load_adj(t)
        if d is None or len(d) < 400 or "AdjClose" not in d:
            continue
        adj[t] = d["AdjClose"].astype(float)
        opn[t] = d["Open"].astype(float)
        craw[t] = d["Close"].astype(float)
    adj = pd.DataFrame(adj).sort_index()
    opn = pd.DataFrame(opn).reindex(adj.index)
    craw = pd.DataFrame(craw).reindex(adj.index)
    me = adj.resample("ME").last()
    mret = me.pct_change()
    wk = adj.resample("W-FRI").last().pct_change()
    on = (opn / craw.shift(1) - 1).rolling(60).sum().resample("ME").last()
    mom = me.shift(1) / me.shift(12) - 1
    tstat = (wk.rolling(26).mean() / wk.rolling(26).std() * np.sqrt(26)).resample("ME").last()

    def z(d):
        return d.sub(d.mean(axis=1), axis=0).div(d.std(axis=1).replace(0, np.nan), axis=0)
    sig = z(mom) + z(tstat) - z(on)

    spy = load_adj("SPY")["AdjClose"].astype(float)
    sma = spy.rolling(200).mean().resample("ME").last().reindex(me.index)
    spm = spy.resample("ME").last().reindex(me.index)
    c = cost_bps / 10000.0
    rr, prev = [], set()
    for i in range(1, len(me)):
        if pd.notna(sma.iloc[i - 1]) and spm.iloc[i - 1] < sma.iloc[i - 1]:
            picks = []
        else:
            s = sig.iloc[i - 1].dropna()
            picks = list(s.sort_values(ascending=False).head(top_n).index)
        ret = mret.iloc[i][picks].mean() if picks else 0.0
        ret -= len(set(picks) ^ prev) / max(top_n, 1) * c
        prev = set(picks)
        rr.append(ret)
    return pd.Series(rr, index=me.index[1:]).dropna()


def main():
    from qtrading import vrp_book, pead_neutral as pn
    eq = equity_unified_book()
    vrp = (0.15 * vrp_book.roc_series()); vrp.index = pd.to_datetime(vrp.index)
    vrp = vrp.resample("ME").sum()
    daily, _, _ = pn.neutral_book()
    pead = ((1 + daily).resample("ME").prod() - 1)

    df = pd.concat([eq.rename("equity"), vrp.rename("vrp"), pead.rename("pead")],
                   axis=1).dropna()
    ppy = 12

    def combine(d):
        w = {c: 1 / d[c].std() for c in d.columns}
        tot = sum(w.values())
        return sum(d[c] * (w[c] / tot) for c in d.columns)

    print("=" * 70)
    print("STEP 32 -- 3-BOOK COMBINE: in-sample vs OUT-OF-SAMPLE (deployable equity)")
    print("=" * 70)
    for label, a, b in [("in-sample 2009-2023", "2009-01-01", "2023-12-31"),
                        ("OOS 2024-2026", "2024-01-01", "2026-12-31")]:
        seg = df[(df.index >= a) & (df.index <= b)]
        if len(seg) < 6:
            print(f"\n  {label}: too few months ({len(seg)})"); continue
        print(f"\n  {label} ({len(seg)} months):")
        for cbk in ["equity", "vrp", "pead"]:
            print(f"    {cbk:<8} Sharpe {gate.sharpe(seg[cbk].to_numpy(),ppy):5.2f}  "
                  f"CAGR {gate.cagr(seg[cbk].to_numpy(),ppy)*100:+6.1f}%")
        comb = combine(seg)
        gate.book_gate(comb.to_numpy(), ppy=ppy, benchmark=seg["equity"].to_numpy(),
                       name=f"combine {label}")
        print(f"    correlations:\n{seg.corr().round(2).to_string()}")


if __name__ == "__main__":
    main()
