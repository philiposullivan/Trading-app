"""Resumable insider cluster-buy gate: price 2,774 FNSPID cluster tickers across
calls, accumulate forward abnormal returns, then bootstrap-gate. Call repeatedly
until it prints DONE."""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
from qtrading import fnspid, insider_gate as g

IC = Path("data/insider")
FWD = 63
CL = IC / "_clusters.csv"
DONE_F = IC / "_done_tickers.json"
AB_F = IC / "_abnret.csv"
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 33.0

# stage clusters once
if not CL.exists():
    df = pd.read_csv(IC / "edgar_purchases.csv", parse_dates=["date"])
    df = df[(df.date >= "2018-01-01") & (df.date <= "2023-09-30")]
    g.clusters(df).to_csv(CL, index=False)
ev = pd.read_csv(CL, parse_dates=["date"])

done = set(json.load(open(DONE_F))) if DONE_F.exists() else set()
spy = fnspid.load_prices("SPY", adjusted=True)["Close"].astype(float)
todo = [t for t in ev.ticker.unique() if t not in done and fnspid.has_prices(t)]

t0, new = time.time(), []
n = 0
for tk in todo:
    if time.time() - t0 > BUDGET:
        break
    done.add(tk); n += 1
    try:
        px = fnspid.load_prices(tk, adjusted=True)
    except Exception:
        continue
    if px.empty:
        continue
    c = px["Close"].astype(float)
    for d in ev.loc[ev.ticker == tk, "date"]:
        fut = c.loc[c.index > d]; sf = spy.loc[spy.index > d]
        if len(fut) <= FWD or len(sf) <= FWD:
            continue
        new.append(float(fut.iloc[FWD] / fut.iloc[0] - 1 - (sf.iloc[FWD] / sf.iloc[0] - 1)))

with open(AB_F, "a") as f:
    for r in new:
        f.write(f"{r}\n")
json.dump(sorted(done), open(DONE_F, "w"))
remaining = len([t for t in ev.ticker.unique() if t not in done and fnspid.has_prices(t)])
print(f"+{n} tickers, +{len(new)} events this call; remaining {remaining}")

if remaining == 0:
    a = np.loadtxt(AB_F)
    rng = np.random.default_rng(7)
    boot = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(5000)])
    lo, hi = np.percentile(boot, [5, 95])
    t = a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))
    print("=" * 60)
    print(f"INSIDER CLUSTER-BUY GATE ({len(a)} events, 63d fwd ABNORMAL vs SPY)")
    print(f"  mean {a.mean()*100:+.2f}%  median {np.median(a)*100:+.2f}%  "
          f"90% CI [{lo*100:+.2f}%, {hi*100:+.2f}%]  win {np.mean(a>0)*100:.0f}%  t={t:+.2f}")
    print(f"  -> {'REAL EDGE (CI excludes 0)' if lo > 0 else 'not significant'}")
    print("DONE")
