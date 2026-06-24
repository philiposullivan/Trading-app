"""STEP 45: strong-cluster (>=4 insiders) market-neutral insider book on liquid
names, and its contribution to the equity+VRP combine (2018-2023 overlap)."""
import numpy as np, pandas as pd
from qtrading import fnspid, gate
from qtrading import deploy_sizer as ds

FWD, WIN, MININS = 63, 7, 4

df = pd.read_csv("data/insider/edgar_purchases.csv", parse_dates=["date"])
df = df[(df.date >= "2018-01-01") & (df.date <= "2023-09-30")]
liquid = set(pd.read_parquet("data/_pit/_dv.parquet").columns)
df = df[df.ticker.isin(liquid)]

# strong-cluster events
events = []
for tk, g in df.groupby("ticker"):
    g = g.sort_values("date"); recs = list(zip(g["date"], g["who"]))
    i = 0
    while i < len(recs):
        j, who = i, set()
        while j < len(recs) and (recs[j][0] - recs[i][0]).days <= WIN:
            who.add(recs[j][1]); j += 1
        if len(who) >= MININS:
            events.append((tk, recs[i][0]))
        i = max(j, i + 1)
print(f"strong-cluster (>={MININS}) events on liquid names: {len(events)}")

spy = fnspid.load_prices("SPY", adjusted=True)["Close"].astype(float)
spyr = spy.pct_change()
px = {}
for tk in set(t for t, _ in events):
    p = fnspid.load_prices(tk, adjusted=True)
    if not p.empty:
        px[tk] = p["Close"].astype(float)

idx = spy.loc["2018-01-01":"2024-01-01"].index
book = pd.Series(0.0, index=idx); cnt = pd.Series(0.0, index=idx)
for tk, d in events:
    if tk not in px:
        continue
    fut = idx[idx > d][:FWD]
    if len(fut) < FWD:
        continue
    r = px[tk].reindex(fut).pct_change().fillna(0.0)
    sr = spyr.reindex(fut).fillna(0.0)
    book.loc[fut] += (r - sr)             # market-neutral (long stock vs SPY)
    cnt.loc[fut] += 1
daily = (book / cnt.replace(0, np.nan)).fillna(0.0)
m = (1 + daily).resample("ME").prod() - 1
m = m[m.index >= "2018-01-01"]
print(f"insider book: {len(m)} months, active {int((m!=0).sum())}, "
      f"Sharpe {gate.sharpe(m.to_numpy(),12):.2f}, ann {gate.cagr(m.to_numpy(),12)*100:+.1f}%, "
      f"maxDD {gate.maxdd(m.to_numpy())*100:+.1f}%")

# combine with equity + VRP on the overlap
b = ds.books()
eq, vrp = b["equity"], b["vrp"]
comb2 = ds.inv_vol(pd.concat([eq.rename("equity"), vrp.rename("vrp")], axis=1).dropna())
dfc = pd.concat([eq.rename("equity"), vrp.rename("vrp"), m.rename("insider")], axis=1).dropna()
print(f"\noverlap {dfc.index[0].date()}..{dfc.index[-1].date()} ({len(dfc)} months)")
print("correlations:\n" + dfc.corr().round(2).to_string())
comb3 = ds.inv_vol(dfc)
ppy = 12
print(f"\n  equity+VRP (overlap)        Sharpe {gate.sharpe(comb2.reindex(dfc.index).dropna().to_numpy(),ppy):.2f}")
print(f"  equity+VRP+insider (overlap) Sharpe {gate.sharpe(comb3.to_numpy(),ppy):.2f}  "
      f"CAGR {gate.cagr(comb3.to_numpy(),ppy)*100:+.1f}%  maxDD {gate.maxdd(comb3.to_numpy())*100:+.1f}%")
