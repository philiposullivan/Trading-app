"""STEP 34: robustness sweep of the VRP book (the validated anchor). A real
premium survives across spread geometry and the IV assumption; an overfit one
does not. Sized at f=0.15 (the deployable sizing). ppy ~ 12 (21-day cycles)."""
import numpy as np
from qtrading import vrp_book
from qtrading import gate

PPY = 252 / vrp_book.H
F = 0.15

print("=" * 70)
print("VRP ROBUSTNESS SWEEP (sized f=0.15; a=short OTM, b=long OTM, mk=IV/RV)")
print("=" * 70)
print(f"  {'a':>5}{'b':>6}{'mk':>5}{'CAGR%':>8}{'Sharpe':>8}{'maxDD%':>8}{'h1':>6}{'h2':>6}")
results = []
for a in (0.03, 0.05, 0.07):
    for b in (0.10, 0.12, 0.15):
        if b <= a:
            continue
        for mk in (1.10, 1.20, 1.30):
            roc = vrp_book.roc_series(markup=mk, a=a, b=b)
            r = (F * roc).to_numpy()
            if len(r) < 30:
                continue
            sh = gate.sharpe(r, PPY)
            h1 = gate.sharpe(r[:len(r) // 2], PPY)
            h2 = gate.sharpe(r[len(r) // 2:], PPY)
            results.append(sh)
            print(f"  {a:>5.2f}{b:>6.2f}{mk:>5.2f}{gate.cagr(r,PPY)*100:>+8.1f}"
                  f"{sh:>8.2f}{gate.maxdd(r)*100:>+8.1f}{h1:>6.2f}{h2:>6.2f}")

arr = np.array(results)
print(f"\n  Sharpe across {len(arr)} configs: min {arr.min():.2f}  median "
      f"{np.median(arr):.2f}  max {arr.max():.2f}")
print(f"  fraction with Sharpe>0.4: {(arr>0.4).mean()*100:.0f}%  "
      f"(robust if most configs clear it)")
print("  VRP is robust if the premium shows across the grid, not one cell.")
