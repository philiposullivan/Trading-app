from qtrading import config
"""
pead_neutral.py -- STEP 29: MARKET-NEUTRAL PEAD book.

The STEP 28 PEAD book was long-biased (positive surprises dominate megacap tech),
so it correlated +0.39 with the equity book -- part of its Sharpe was bull-market
BETA, not pure event alpha. This version is dollar-neutral: every day we
cross-sectionally DEMEAN the open positions (weights sum to zero, gross exposure
1), which removes the common market/sector move and isolates the relative drift.

A genuinely good PEAD signal should still pass the gate market-neutral, AND its
correlation with the equity book should collapse toward zero -> a better
diversifier -> a bigger lift in the combination engine.

Sandbox-only: uses the cached 26-name earnings + cached prices.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from qtrading import gate

ROOT = config.PROJECT_ROOT
EARN = ROOT / "data" / "earnings"
UNI = ROOT / "data" / "unified"
HOLD = 42


def load_px(sym):
    p = UNI / f"{sym}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col="Date", parse_dates=True).sort_index()
    return (df["AdjClose"] if "AdjClose" in df else df["Close"]).astype(float)


def neutral_book():
    syms = [p.stem for p in EARN.glob("*.csv")]
    px = {s: load_px(s) for s in syms}
    px = {s: v for s, v in px.items() if v is not None and len(v) > 100}
    price = pd.DataFrame(px).sort_index()
    rets = price.pct_change()

    # raw weight matrix: w[d, s] = standardized surprise while position is open
    W = pd.DataFrame(0.0, index=rets.index, columns=rets.columns)
    nev = 0
    for s in px:
        ev = pd.read_csv(EARN / f"{s}.csv", parse_dates=["reportedDate"]).sort_values("reportedDate")
        sd = ev["surprisePct"]
        ev["sue"] = (sd - sd.median()) / (sd.std() + 1e-9)
        for _, e in ev.iterrows():
            sue = e["sue"]
            if not np.isfinite(sue) or sue == 0:
                continue
            fut = rets.index[rets.index > e["reportedDate"]]
            if len(fut) <= HOLD:
                continue
            W.loc[fut[:HOLD], s] = np.clip(sue, -3, 3)
            nev += 1

    # per-day market-neutralisation: demean across open names, gross-normalise
    Wv = W.to_numpy()
    out = np.zeros_like(Wv)
    for i in range(Wv.shape[0]):
        row = Wv[i]
        nz = row != 0
        k = nz.sum()
        if k < 2:
            continue
        d = row.copy()
        d[nz] = row[nz] - row[nz].mean()
        g = np.abs(d).sum()
        if g > 0:
            out[i] = d / g
    Wn = pd.DataFrame(out, index=W.index, columns=W.columns)
    book_daily = (Wn * rets).sum(axis=1)
    return book_daily, len(px), nev


def equity_monthly():
    df = pd.read_parquet("data/_pit/_returns.parquet")
    s = df["on"].dropna(); s.index = pd.to_datetime(s.index)
    return s


def vrp_monthly(f=0.15):
    from qtrading import vrp_book
    r = (f * vrp_book.roc_series()); r.index = pd.to_datetime(r.index)
    return r.resample("ME").sum()


def main():
    daily, nsym, nev = neutral_book()
    pead = ((1 + daily).resample("ME").prod() - 1)
    pead = pead[pead.index >= "2009-01-01"]
    print("=" * 70)
    print(f"MARKET-NEUTRAL PEAD ({nsym} names, {nev} events, {len(pead)} months)")
    print("=" * 70)
    gate.book_gate(pead.to_numpy(), ppy=12, name="PEAD neutral")

    eq, vrp = equity_monthly(), vrp_monthly()
    df = pd.concat([eq.rename("equity"), vrp.rename("vrp"), pead.rename("pead_n")],
                   axis=1).dropna()
    print(f"\n  3-book overlap {df.index[0].date()}..{df.index[-1].date()} "
          f"({len(df)} months)")
    print("  correlations:")
    print(df.corr().round(2).to_string())
    rho = df["equity"].corr(df["pead_n"])
    print(f"\n  equity-PEAD correlation: was +0.39 (long-biased) -> now {rho:+.2f} "
          f"(neutral)")

    ppy = 12
    w = {c: 1 / df[c].std() for c in df.columns}
    tot = sum(w.values())
    comb = sum(df[c] * (w[c] / tot) for c in df.columns)
    print("\n  inverse-vol 3-book combine (with NEUTRAL pead):")
    gate.book_gate(comb.to_numpy(), ppy=ppy, benchmark=df["equity"].to_numpy(),
                   name="equity+VRP+PEADn")
    s2 = gate.sharpe((0.5 * df["equity"] + 0.5 * df["vrp"]).to_numpy(), ppy)
    print(f"\n  Sharpe ladder: 2-book {s2:.2f} -> 3-book {gate.sharpe(comb.to_numpy(), ppy):.2f}")


if __name__ == "__main__":
    main()
