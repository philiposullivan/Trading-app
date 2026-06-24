"""Rebuild data/_pit/_dv.parquet robustly (a prior write was truncated).
Two passes: (1) per-ticker mean dv to pick the TOPK most-liquid candidates
without holding the full panel, (2) pivot only those candidates. Writes to a
temp path then renames, so a partial write can never poison the cache again."""
import glob, os, time
import numpy as np, pandas as pd

TOPK = 800
PARTS = []
for p in sorted(glob.glob("data/_pit/parts/part_*.parquet")):
    try:
        pd.read_parquet(p, columns=["ticker"]).head(1); PARTS.append(p)
    except Exception:
        print("skip", p)

t0 = time.time()
# Pass 1: incremental sum/count of dv per ticker -> mean.
sums, cnts = {}, {}
for p in PARTS:
    d = pd.read_parquet(p, columns=["ticker", "craw", "vol"])
    d["dv"] = d["craw"].astype("float64") * d["vol"].astype("float64")
    g = d.groupby("ticker")["dv"].agg(["sum", "count"])
    for tk, row in g.iterrows():
        sums[tk] = sums.get(tk, 0.0) + row["sum"]
        cnts[tk] = cnts.get(tk, 0) + row["count"]
mean = pd.Series({tk: sums[tk] / cnts[tk] for tk in sums if cnts[tk] > 0})
keep = set(mean.sort_values(ascending=False).head(TOPK).index)
print(f"pass1 {time.time()-t0:.1f}s, kept {len(keep)} candidates")

# Pass 2: collect dv rows only for kept tickers, pivot, write.
rows = []
for p in PARTS:
    d = pd.read_parquet(p, columns=["ticker", "date", "craw", "vol"])
    d = d[d["ticker"].isin(keep)]
    d["dv"] = (d["craw"].astype("float32") * d["vol"].astype("float32"))
    rows.append(d[["ticker", "date", "dv"]])
big = pd.concat(rows, ignore_index=True).drop_duplicates(["date", "ticker"])
dv = big.pivot(index="date", columns="ticker", values="dv").astype("float32")
dv.index = pd.to_datetime(dv.index)
tmp = "data/_pit/_dv_tmp.parquet"
dv.to_parquet(tmp)
os.replace(tmp, "data/_pit/_dv.parquet")
print(f"DONE {dv.shape} in {time.time()-t0:.1f}s")
