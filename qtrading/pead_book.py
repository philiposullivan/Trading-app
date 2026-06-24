from qtrading import config
"""
pead_book.py -- turn the PEAD signal (STEP 27, IC +0.20 @ 42d) into a tradeable
return stream and drop it into the combination engine as a THIRD real book.

Event-driven long/short: after each earnings report, take a position in the
direction of the standardized surprise (sue), held 42 trading days, entered the
day AFTER the report (no look-ahead). Daily book return = average across all
open positions; resampled to monthly to align with the equity + VRP books.

Uses the cached earnings (data/earnings/, whatever the rate-limited fetch got so
far) + cached prices (data/unified/). Runs fully in the sandbox.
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


def pead_daily(weight="sue"):
    syms = [p.stem for p in EARN.glob("*.csv")]
    px = {s: load_px(s) for s in syms}
    px = {s: v for s, v in px.items() if v is not None and len(v) > 100}
    idx = pd.DatetimeIndex(sorted(set().union(*[v.index for v in px.values()])))
    rets = {s: px[s].reindex(idx).pct_change() for s in px}

    book = pd.Series(0.0, index=idx)
    count = pd.Series(0.0, index=idx)
    n_events = 0
    for s in px:
        ev = pd.read_csv(EARN / f"{s}.csv", parse_dates=["reportedDate"])
        sd = ev["surprisePct"]
        ev["sue"] = (sd - sd.median()) / (sd.std() + 1e-9)
        for _, e in ev.iterrows():
            sue = e["sue"]
            if not np.isfinite(sue) or sue == 0:
                continue
            fut = idx[idx > e["reportedDate"]]
            if len(fut) <= HOLD:
                continue
            window = fut[:HOLD]
            w = np.sign(sue) if weight == "sign" else np.clip(sue, -3, 3)
            r = rets[s].reindex(window).fillna(0.0)
            book.loc[window] += w * r
            count.loc[window] += abs(w)
            n_events += 1
    daily = (book / count.replace(0, np.nan)).fillna(0.0)
    return daily, len(px), n_events


def monthly(daily, start="2009-01-01"):
    m = (1 + daily).resample("ME").prod() - 1
    return m[m.index >= start]


def equity_monthly():
    df = pd.read_parquet("data/_pit/_returns.parquet")
    s = df["on"].dropna(); s.index = pd.to_datetime(s.index)
    return s


def vrp_monthly(f=0.15):
    from qtrading import vrp_book
    r = (f * vrp_book.roc_series())
    r.index = pd.to_datetime(r.index)
    return r.resample("ME").sum()


def main():
    daily, nsym, nev = pead_daily(weight="sue")
    pead = monthly(daily)
    print("=" * 70)
    print(f"PEAD BOOK (event-driven L/S, sue-weighted, {HOLD}d hold)")
    print(f"  {nsym} names, {nev} events, {len(pead)} months "
          f"{pead.index[0].date()}..{pead.index[-1].date()}")
    print("=" * 70)
    gate.book_gate(pead.to_numpy(), ppy=12, name="PEAD L/S")

    # --- combine with the two existing real books ---
    eq, vrp = equity_monthly(), vrp_monthly()
    df = pd.concat([eq.rename("equity"), vrp.rename("vrp"), pead.rename("pead")],
                   axis=1).dropna()
    print(f"\n  3-book overlap: {df.index[0].date()}..{df.index[-1].date()} "
          f"({len(df)} months)")
    print("  correlation matrix:")
    print(df.corr().round(2).to_string())

    ppy = 12
    for name in ["equity", "vrp", "pead"]:
        print(f"    {name:<8} standalone Sharpe {gate.sharpe(df[name].to_numpy(), ppy):.2f}")

    # inverse-vol combine of all three
    w = {c: 1 / df[c].std() for c in df.columns}
    tot = sum(w.values())
    comb = sum(df[c] * (w[c] / tot) for c in df.columns)
    print("\n  inverse-vol 3-book combine:")
    gate.book_gate(comb.to_numpy(), ppy=ppy, benchmark=df["equity"].to_numpy(),
                   name="equity+VRP+PEAD")

    s2 = gate.sharpe((0.5 * df["equity"] + 0.5 * df["vrp"]).to_numpy(), ppy)
    s3 = gate.sharpe(comb.to_numpy(), ppy)
    print(f"\n  Sharpe ladder: 2-book ~{s2:.2f}  ->  3-book ~{s3:.2f}  "
          f"(lift {s3 - s2:+.2f})")
    print("  NOTE: PEAD here uses only the rate-limited 26-name subset; the full")
    print("  85-name fetch should sharpen it. Caveat from STEP 27 stands.")


if __name__ == "__main__":
    main()
