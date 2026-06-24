"""STEP 35: diagnose the PEAD OOS decay (STEP 32). Year-by-year return + Sharpe
of the market-neutral PEAD book, to see whether the edge faded recently or is
just noisy on the 26-name subset."""
import numpy as np
import pandas as pd
from qtrading import gate
from qtrading import pead_neutral as pn

daily, nsym, nev = pn.neutral_book()
daily = daily[daily.index >= "2009-01-01"]
print("=" * 60)
print(f"PEAD (market-neutral) YEAR-BY-YEAR  ({nsym} names, {nev} events)")
print("=" * 60)
print(f"  {'year':>6}{'return%':>10}{'Sharpe':>9}{'days':>7}")
rows = []
for y, g in daily.groupby(daily.index.year):
    ret = (1 + g).prod() - 1
    sh = gate.sharpe(g.to_numpy(), 252)
    rows.append((y, ret, sh))
    print(f"  {y:>6}{ret*100:>+10.1f}{sh:>9.2f}{len(g):>7}")

pre = daily[daily.index < "2022-01-01"]
post = daily[daily.index >= "2022-01-01"]
print(f"\n  2009-2021: ann {gate.cagr(pre.to_numpy(),252)*100:+.1f}%  "
      f"Sharpe {gate.sharpe(pre.to_numpy(),252):.2f}")
print(f"  2022-2026: ann {gate.cagr(post.to_numpy(),252)*100:+.1f}%  "
      f"Sharpe {gate.sharpe(post.to_numpy(),252):.2f}")
yrs = [r[2] for r in rows]
print(f"\n  yearly Sharpe: {sum(s>0 for s in yrs)}/{len(yrs)} positive; "
      f"recent 5y {sum(s>0 for s in yrs[-5:])}/5 positive")
print("  Read: a steady fade across years = real decay; one bad recent year on a")
print("  tiny tech-heavy subset = likely noise the full universe could fix.")
