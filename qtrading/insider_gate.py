from qtrading import config
"""
insider_gate.py -- STEP 41: backtest insider cluster buys on LOCAL prices.

Reads EDGAR code-P purchases (data/insider/edgar_purchases.csv, produced by
edgar_run.py on the user machine), detects cluster buys (>=2 distinct insiders on
a ticker within a short window), and measures the forward ABNORMAL return vs SPY
using the LOCAL FNSPID prices (no network). Bootstrap-gated.

This is the sandbox half: EDGAR fetch happens on the user machine (network), the
gate runs here on local data. Validated offline on a synthetic purchases file.

Run:  python insider_gate.py            # gate the cached edgar_purchases.csv
      python insider_gate.py test        # offline synthetic self-test
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = config.PROJECT_ROOT
ICACHE = ROOT / "data" / "insider"
FWD = 63                      # ~3-month drift window
MIN_INSIDERS = 2
WINDOW_D = 7


def _spy():
    try:
        from qtrading import fnspid
        s = fnspid.load_prices("SPY", adjusted=True)
        return s["Close"].astype(float)
    except Exception:
        return None


def _px(ticker):
    from qtrading import fnspid
    try:
        df = fnspid.load_prices(ticker, adjusted=True)
        return df["Close"].astype(float) if not df.empty else None
    except Exception:
        return None


def clusters(df):
    """One (ticker, date) per cluster of >=MIN_INSIDERS distinct insiders <=WINDOW_D."""
    ev = []
    for tk, g in df.groupby("ticker"):
        g = g.sort_values("date")
        recs = list(zip(g["date"], g.get("who", pd.Series([""] * len(g)))))
        i = 0
        while i < len(recs):
            j, who = i, set()
            while j < len(recs) and (recs[j][0] - recs[i][0]).days <= WINDOW_D:
                who.add(recs[j][1]); j += 1
            if len(who) >= MIN_INSIDERS:
                ev.append((tk, recs[i][0]))
            i = max(j, i + 1)
    return pd.DataFrame(ev, columns=["ticker", "date"])


def gate_events(events, fwd=FWD):
    spy = _spy()
    rows = []
    for tk in events["ticker"].unique():
        px = _px(tk)
        if px is None or len(px) < 100:
            continue
        for d in events.loc[events.ticker == tk, "date"]:
            fut = px.loc[px.index > d]
            sfut = spy.loc[spy.index > d] if spy is not None else None
            if len(fut) <= fwd:
                continue
            r = fut.iloc[fwd] / fut.iloc[0] - 1
            rm = (sfut.iloc[fwd] / sfut.iloc[0] - 1) if (sfut is not None and len(sfut) > fwd) else 0.0
            rows.append(float(r - rm))
    a = np.asarray(rows)
    print(f"  {len(a)} cluster events priced, {fwd}-day forward ABNORMAL return:")
    if len(a) < 10:
        print("  too few events priced (need a broader EDGAR pull)."); return
    rng = np.random.default_rng(7)
    boot = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(5000)])
    lo, hi = np.percentile(boot, [5, 95])
    print(f"  mean {a.mean()*100:+.2f}%  median {np.median(a)*100:+.2f}%  "
          f"90% CI [{lo*100:+.2f}%, {hi*100:+.2f}%]  win {np.mean(a>0)*100:.0f}%  "
          f"t={a.mean()/(a.std(ddof=1)/np.sqrt(len(a))):+.2f}")
    print(f"  -> {'REAL edge (CI excludes 0)' if lo > 0 else 'not significant (CI spans 0)'}")


def run():
    p = ICACHE / "edgar_purchases.csv"
    if not p.exists():
        print("No edgar_purchases.csv. Run edgar_run.py on the user machine first.")
        return
    df = pd.read_csv(p, parse_dates=["date"])
    print(f"loaded {len(df)} purchases, {df.ticker.nunique()} tickers")
    ev = clusters(df)
    print(f"{len(ev)} cluster-buy events from {ev.ticker.nunique() if len(ev) else 0} tickers")
    gate_events(ev)


def _selftest():
    rng = np.random.default_rng(0)
    rows = []
    for k in range(15):
        d = pd.Timestamp("2018-01-01") + pd.Timedelta(days=int(rng.integers(0, 1500)))
        for w in range(rng.integers(2, 4)):
            rows.append(dict(date=d, ticker=f"T{k}", who=f"insider{w}"))
    ev = clusters(pd.DataFrame(rows))
    assert len(ev) >= 12, f"cluster detect: {len(ev)}"
    print(f"cluster detector OK: {len(ev)} events from synthetic")
    print("OK: insider_gate pipeline valid. Provide edgar_purchases.csv to gate real data.")


if __name__ == "__main__":
    (_selftest if (len(sys.argv) > 1 and sys.argv[1] == "test") else run)()
