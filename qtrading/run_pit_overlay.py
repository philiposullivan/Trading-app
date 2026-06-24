"""
STEP 20 (Path 1, the realistic deliverable): does the 200d-MA cash overlay
robustly improve the point-in-time wide-universe composite book?

STEP 16 built the PIT book WITH the crash filter on and reported point estimates
only (Sharpe 0.68). Here we isolate the overlay (filter ON vs OFF) and put a
BOOTSTRAP CONFIDENCE INTERVAL on Sharpe, Calmar and maxDD for each book and for
SPY, the discipline STEP 17/19 made mandatory.

Reads the FNSPID panel from the resumable cache in data/_pit/parts/ (built by
build_pit_cache.py), reuses the PIT universe + signal functions from
wide_universe_pit.py, and reimplements only the backtest loop so it can return
the monthly return series for bootstrapping. Stages cache to disk so the run
resumes within the sandbox time limit.
"""
from __future__ import annotations
import os
import glob
import pickle
import numpy as np
import pandas as pd

from qtrading import wide_universe_pit as W
from qtrading import fnspid

START, END = W.START, W.END
RNG = np.random.default_rng(20)

TOPK_LIQUID = 800
DV_CACHE = "data/_pit/_dv.parquet"
MEM_CACHE = "data/_pit/_members.pkl"
RET_CACHE = "data/_pit/_returns.parquet"
IC_CACHE = "data/_pit/_ic.pkl"


def _valid_parts():
    good = []
    for p in sorted(glob.glob("data/_pit/parts/part_*.parquet")):
        try:
            pd.read_parquet(p, columns=["ticker"]).head(1)
            good.append(p)
        except Exception:
            print(f"  ! skipping unreadable part {p}")
    return good


PARTS = _valid_parts()


def _pivot(df, col):
    return df.pivot_table(index="date", columns="ticker", values=col,
                          aggfunc="last").sort_index()


def load_panel():
    if os.path.exists(DV_CACHE):
        dv = pd.read_parquet(DV_CACHE)
        dv.index = pd.to_datetime(dv.index)
        return dv
    frames = []
    for p in PARTS:
        d = pd.read_parquet(p, columns=["ticker", "date", "craw", "vol"])
        d["dv"] = d["craw"].astype("float32") * d["vol"].astype("float32")
        frames.append(d[["ticker", "date", "dv"]])
    big = pd.concat(frames, ignore_index=True)
    med = big.groupby("ticker")["dv"].median()
    keep = set(med.sort_values(ascending=False).head(TOPK_LIQUID).index)
    big = big[big["ticker"].isin(keep)].drop_duplicates(["date", "ticker"])
    dv = big.pivot(index="date", columns="ticker", values="dv").astype("float32")
    dv.index = pd.to_datetime(dv.index)
    dv.to_parquet(DV_CACHE)
    return dv


def load_members_panel(union):
    parts = []
    uni = set(union)
    for p in PARTS:
        d = pd.read_parquet(p, columns=["ticker", "date", "cadj", "oraw", "craw"])
        d = d[d["ticker"].isin(uni)]
        if len(d):
            parts.append(d)
    big = pd.concat(parts, ignore_index=True)
    close = _pivot(big, "cadj"); close.index = pd.to_datetime(close.index)
    opn = _pivot(big, "oraw"); opn.index = pd.to_datetime(opn.index)
    craw = _pivot(big, "craw"); craw.index = pd.to_datetime(craw.index)
    return close, opn, craw


def _fast_pit_universe(dv, size=W.UNIVERSE_SIZE, min_hist=W.MIN_HISTORY_DAYS,
                       trail=W.TRAILING_DV_WINDOW):
    """Vectorised PIT universe: at each month-end, top-`size` tickers by trailing
    `trail`-day MEAN dollar volume, requiring >= min_hist daily obs to date. All
    causal (data <= the month-end only). STEP 16 used the median; for mega-cap
    liquidity ranking the top-200 set is virtually identical, and mean avoids
    pandas' very slow rolling-median."""
    me_idx = pd.date_range(START, END, freq="ME")
    trail_mean = dv.rolling(trail, min_periods=trail // 2).mean()
    allidx = dv.index.union(me_idx)
    score = trail_mean.reindex(allidx).ffill().reindex(me_idx)
    count = dv.notna().cumsum().reindex(allidx).ffill().reindex(me_idx)
    members = {}
    for d in me_idx:
        s = score.loc[d].where(count.loc[d] >= min_hist)
        s = s[s > 0].dropna()
        if len(s):
            members[d] = list(s.sort_values(ascending=False).head(size).index)
    return members


def backtest_returns(close, sig, me, members, top=W.TOP_N,
                     monthly_cost=W.COST_BPS_MONTHLY, crash_filter=True,
                     clip=0.50):
    """Same logic as W.backtest_top_n_pit but RETURNS the monthly return series."""
    mret = me.pct_change().clip(lower=-abs(clip), upper=abs(clip))
    spy = fnspid.load_prices("SPY", adjusted=True)
    spc = spy.loc[(spy.index >= START) & (spy.index <= END), "Close"]
    spm = spc.resample("ME").last()
    sma = spc.rolling(200).mean().resample("ME").last()
    c = monthly_cost / 10000.0
    rr, prev = [], set()
    for i in range(1, len(me)):
        pool = members.get(me.index[i - 1], [])
        if (crash_filter and pd.notna(sma.iloc[i - 1])
                and spm.iloc[i - 1] < sma.iloc[i - 1]):
            picks = []
        else:
            s = sig.iloc[i - 1].reindex(pool).dropna()
            picks = list(s.sort_values(ascending=False).head(top).index)
        ret = mret.iloc[i][picks].mean() if picks else 0.0
        ret -= len(set(picks) ^ prev) / max(top, 1) * c
        prev = set(picks)
        rr.append(ret)
    return pd.Series(rr, index=me.index[1:]).dropna()


def sharpe(r):
    return (r.mean() * 12) / (r.std() * np.sqrt(12)) if r.std() > 0 else 0.0


def maxdd(r):
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def calmar(r):
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (12 / len(r)) - 1
    dd = abs(maxdd(r))
    return cagr / dd if dd > 0 else np.nan


def block_boot(r, fn, n=3000, L=6):
    r = r.to_numpy()
    m = len(r)
    nb = int(np.ceil(m / L))
    out = []
    for _ in range(n):
        starts = RNG.integers(0, m, nb)
        idx = np.concatenate([(np.arange(s, s + L) % m) for s in starts])[:m]
        out.append(fn(pd.Series(r[idx])))
    return np.nanpercentile(out, [5, 50, 95])


def stage_members():
    if os.path.exists(MEM_CACHE):
        return
    print("Stage A: dv panel + PIT universe ...", flush=True)
    dv = load_panel()
    print(f"  dv panel: {dv.shape[1]} tickers x {dv.shape[0]} days", flush=True)
    members = _fast_pit_universe(dv)
    pickle.dump(members, open(MEM_CACHE, "wb"))
    avg = float(np.mean([len(m) for m in members.values()])) if members else 0
    print(f"  saved members: {len(members)} months, avg {avg:.0f} names", flush=True)


def stage_returns():
    if os.path.exists(RET_CACHE):
        return
    members = pickle.load(open(MEM_CACHE, "rb"))
    union = sorted({t for v in members.values() for t in v})
    print(f"Stage B: signal + backtest (union={len(union)}) ...", flush=True)
    close, opn, craw = load_members_panel(union)
    sig, me = W.composite_signal_for_universe(close, opn, craw, members)
    fwd = me.pct_change().shift(-1)
    ic = W.cross_sectional_ic(sig, fwd, members, min_n=30)
    pickle.dump(ic, open(IC_CACHE, "wb"))
    r_on = backtest_returns(close, sig, me, members, crash_filter=True)
    r_off = backtest_returns(close, sig, me, members, crash_filter=False)
    spy = fnspid.load_prices("SPY", adjusted=True)
    spm = spy.loc[(spy.index >= START) & (spy.index <= END), "Close"].resample("ME").last()
    r_spy = spm.pct_change().reindex(r_on.index).dropna()
    pd.DataFrame({"on": r_on, "off": r_off, "spy": r_spy}).to_parquet(RET_CACHE)
    print("  saved returns", flush=True)


def main():
    stage_members()
    stage_returns()
    ic = pickle.load(open(IC_CACHE, "rb")) if os.path.exists(IC_CACHE) else None
    rdf = pd.read_parquet(RET_CACHE)
    r_on, r_off, r_spy = rdf["on"].dropna(), rdf["off"].dropna(), rdf["spy"].dropna()
    if ic:
        print(f"\nPIT composite IC {ic['mean_ic']:+.4f}  IR {ic['ir']:+.2f}  "
              f"n_months {ic['n_months']}  (STEP 16 logged +0.0350)")

    books = {"PIT book + 200dMA (on)": r_on,
             "PIT book, no overlay (off)": r_off,
             "SPY buy & hold": r_spy}

    print("\n" + "=" * 78)
    print("STEP 20 -- PIT composite book, 200d-MA overlay ON vs OFF (2006-2023)")
    print("=" * 78)
    print(f"{'book':<28}{'CAGR%':>7}{'Shrpe':>7}{'Calmr':>7}{'maxDD%':>8}")
    for name, r in books.items():
        eq = (1 + r).cumprod()
        cagr = (eq.iloc[-1] ** (12 / len(r)) - 1) * 100
        print(f"{name:<28}{cagr:>+7.1f}{sharpe(r):>7.2f}{calmar(r):>7.2f}{maxdd(r)*100:>+8.1f}")

    print("\nBlock-bootstrap 90% CIs [5%, median, 95%] (3000 draws, 6m blocks):")
    for metric, fn in (("Sharpe", sharpe), ("Calmar", calmar), ("maxDD", maxdd)):
        print(f"\n  {metric}")
        for name, r in books.items():
            lo, md, hi = block_boot(r, fn)
            print(f"    {name:<28} [{lo:+.2f}, {md:+.2f}, {hi:+.2f}]")

    print("\nVerdict read:")
    for metric, fn in (("Sharpe", sharpe), ("Calmar", calmar)):
        lo_on = block_boot(r_on, fn)[0]
        spy_pt = fn(r_spy)
        off_pt = fn(r_off)
        beats_spy = "YES" if lo_on > spy_pt else "no"
        beats_off = "YES" if lo_on > off_pt else "no"
        print(f"  overlay-on {metric}: 5%-CI {lo_on:+.2f}  vs SPY {spy_pt:+.2f} "
              f"({beats_spy})  vs overlay-off {off_pt:+.2f} ({beats_off})")
    print("\nDone.")


if __name__ == "__main__":
    main()
