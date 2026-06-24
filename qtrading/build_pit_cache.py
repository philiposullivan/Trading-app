"""Resumable FNSPID panel cache -- per-call part files (fast save, no re-merge).

Each call reads each ticker CSV ONCE (file carries 'adj close'), keeps the
2006-2023 window if >= MIN_HISTORY_DAYS rows, and writes ONE part file holding
that call's batch as four wide frames stacked with a key level. Call repeatedly
until it prints 'DONE'. Final assembly happens in run_pit_overlay.py.

parts: data/_pit/parts/part_<k>.parquet  (long: ticker,date,cadj,oraw,craw,vol)
state: data/_pit/parts/_done.json
"""
from __future__ import annotations
import os, sys, json, time, glob
from pathlib import Path
import pandas as pd
from qtrading import fnspid

START, END = "2006-01-01", "2023-12-31"
MIN_HISTORY_DAYS = 1500
PARTS = Path("data/_pit/parts"); PARTS.mkdir(parents=True, exist_ok=True)
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 33.0

DONEP = PARTS / "_done.json"
# Recover progress from whatever part files already exist (robust to a prior
# call that was killed mid-save before it could checkpoint _done.json).
done = set()
if DONEP.exists():
    done = set(json.load(open(DONEP)))
else:
    # one-time recovery from part files if a prior checkpoint was lost
    for pf in glob.glob(str(PARTS / "part_*.parquet")):
        try:
            done |= set(pd.read_parquet(pf, columns=["ticker"])["ticker"].unique())
        except Exception:
            pass
available = fnspid.available_tickers()
todo = [t for t in available if t not in done]
FNDIR = Path(os.environ.get("FNSPID_DIR", "FNSPID")) / "Stock_price" / "full_history"

rows = []
t0 = time.time(); n = 0
for t in todo:
    if time.time() - t0 > BUDGET:
        break
    p = FNDIR / f"{t}.csv"
    done.add(t)
    if not p.exists():
        continue
    try:
        df = pd.read_csv(p, usecols=["date", "open", "close", "adj close", "volume"])
    except Exception:
        continue
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df = df[(df["date"] >= START) & (df["date"] <= END)]
    if len(df) < MIN_HISTORY_DAYS:
        continue
    df = df.rename(columns={"adj close": "cadj", "open": "oraw",
                            "close": "craw", "volume": "vol"})
    df["ticker"] = t
    rows.append(df[["ticker", "date", "cadj", "oraw", "craw", "vol"]])
    n += 1

if rows:
    k = len(glob.glob(str(PARTS / "part_*.parquet")))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(PARTS / f"part_{k:03d}.parquet", index=False)
json.dump(sorted(done), open(DONEP, "w"))
remaining = len([t for t in available if t not in done])
print(f"[cache] +{n} kept this call; {len(done)}/{len(available)} scanned; "
      f"{remaining} remaining ({time.time()-t0:.1f}s)")
print("DONE" if remaining == 0 else "MORE")
