"""
deploy_sizer.py -- STEP 33: turn the validated combine into a deployable book
sized to a chosen DRAWDOWN BUDGET (not to a return target). Reports, for each
maxDD budget, the leverage and the expected return.

Two cores:
  - 2-book (equity + VRP): the most ROBUST core, since PEAD decayed OOS (STEP 32).
  - 3-book (+ neutral-PEAD): slightly higher in-sample, weaker recent.
Honest: equity component is survivorship-tilted, so CAGR is an upper estimate.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from qtrading import gate
from qtrading import oos_combine2 as oc
from qtrading import vrp_book
from qtrading import pead_neutral as pn

FIN = 0.05
PPY = 12


def books():
    eq = oc.equity_unified_book()
    vrp = (0.15 * vrp_book.roc_series()); vrp.index = pd.to_datetime(vrp.index)
    vrp = vrp.resample("ME").sum()
    daily, _, _ = pn.neutral_book()
    pead = ((1 + daily).resample("ME").prod() - 1)
    return pd.concat([eq.rename("equity"), vrp.rename("vrp"),
                      pead.rename("pead")], axis=1).dropna()


def inv_vol(d):
    w = {c: 1 / d[c].std() for c in d.columns}
    tot = sum(w.values())
    return sum(d[c] * (w[c] / tot) for c in d.columns)


def lever(r, L):
    return L * r - (L - 1) * FIN / PPY


def size_to_dd(r, budgets=(-0.10, -0.15, -0.20, -0.25, -0.30)):
    base_dd = gate.maxdd(r.to_numpy())
    rows = []
    for bud in budgets:
        L = 1.0
        for _ in range(400):
            dd = gate.maxdd(lever(r, L).to_numpy())
            if dd <= bud:
                break
            L += 0.05
        rl = lever(r, L).to_numpy()
        cg = gate.cagr(rl, PPY)
        rows.append((bud, L, cg, (1 + cg) ** 0.25 - 1, gate.maxdd(rl),
                     gate.sharpe(rl, PPY)))
    return base_dd, rows


def report(name, r):
    print(f"\n  === {name} ===")
    print(f"  unlevered: CAGR {gate.cagr(r.to_numpy(),PPY)*100:+.1f}%  "
          f"Sharpe {gate.sharpe(r.to_numpy(),PPY):.2f}  "
          f"vol {r.std()*np.sqrt(12)*100:.0f}%  maxDD {gate.maxdd(r.to_numpy())*100:+.1f}%")
    _, rows = size_to_dd(r)
    print(f"  {'DD budget':>10}{'leverage':>10}{'CAGR%':>8}{'/qtr%':>8}{'realDD%':>9}{'Sharpe':>8}")
    for bud, L, cg, pq, dd, sh in rows:
        print(f"  {bud*100:>9.0f}%{L:>9.2f}x{cg*100:>+8.1f}{pq*100:>+8.2f}"
              f"{dd*100:>+9.1f}{sh:>8.2f}")


def main():
    df = books()
    print("=" * 72)
    print("STEP 33 -- DEPLOYMENT SIZER (return at a chosen drawdown budget)")
    print(f"  full window {df.index[0].date()}..{df.index[-1].date()} ({len(df)} mo)")
    print("=" * 72)
    report("2-book core  (equity + VRP) [robust]", inv_vol(df[["equity", "vrp"]]))
    report("3-book combine (+ neutral PEAD)", inv_vol(df[["equity", "vrp", "pead"]]))
    print("\n  NOTE: equity is survivorship-tilted, so CAGR here is an UPPER bound.")
    print("  Honest planning: shave ~30-40% off these CAGRs for live expectations.")
    print("  No setting reaches 10%/qtr -- vol drag caps it (STEP 30).")


if __name__ == "__main__":
    main()
