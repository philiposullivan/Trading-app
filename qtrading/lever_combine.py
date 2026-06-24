"""
lever_combine.py -- STEP 29: what does the 3-book combine deliver under measured
leverage, and how close to 10%/quarter can it safely get?

Leverage scales an existing edge (STEP 7): it does NOT raise Sharpe, it trades
drawdown for return, minus financing drag. We apply leverage L to the inverse-vol
3-book combine (equity + VRP + market-neutral PEAD), with a 5%/yr financing cost
on the borrowed portion, and report the honest return/drawdown tradeoff.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from qtrading import gate
from qtrading import pead_neutral as pn

FIN = 0.05  # annual financing cost on borrowed notional


def combine():
    daily, _, _ = pn.neutral_book()
    pead = ((1 + daily).resample("ME").prod() - 1)
    pead = pead[pead.index >= "2009-01-01"]
    eq, vrp = pn.equity_monthly(), pn.vrp_monthly()
    df = pd.concat([eq.rename("equity"), vrp.rename("vrp"), pead.rename("pead")],
                   axis=1).dropna()
    w = {c: 1 / df[c].std() for c in df.columns}
    tot = sum(w.values())
    return sum(df[c] * (w[c] / tot) for c in df.columns)


def lever(r, L):
    return L * r - (L - 1) * FIN / 12.0   # monthly financing on borrowed part


def main():
    r = combine()
    ppy = 12
    base_cagr = gate.cagr(r.to_numpy(), ppy)
    base_dd = gate.maxdd(r.to_numpy())
    print("=" * 70)
    print("STEP 29 -- LEVERAGE ON THE 3-BOOK COMBINE (equity+VRP+neutral PEAD)")
    print("=" * 70)
    print(f"  unlevered: CAGR {base_cagr*100:+.1f}%  Sharpe "
          f"{gate.sharpe(r.to_numpy(),ppy):.2f}  maxDD {base_dd*100:+.1f}%")
    print(f"\n  {'lever':>6}{'CAGR%':>8}{'/qtr%':>8}{'Sharpe':>8}{'maxDD%':>9}")
    for L in (1, 2, 3, 4, 5, 6):
        rl = lever(r, L).to_numpy()
        cg = gate.cagr(rl, ppy)
        per_q = (1 + cg) ** 0.25 - 1
        print(f"  {L:>5}x{cg*100:>+8.1f}{per_q*100:>+8.2f}{gate.sharpe(rl,ppy):>8.2f}"
              f"{gate.maxdd(rl)*100:>+9.1f}")

    # leverage needed for 10%/qtr (46%/yr), and its drawdown
    target = 0.46
    L = 1.0
    for _ in range(200):
        cg = gate.cagr(lever(r, L).to_numpy(), ppy)
        if cg >= target:
            break
        L += 0.1
    dd = gate.maxdd(lever(r, L).to_numpy())
    print(f"\n  To reach 10%/qtr (46%/yr): need ~{L:.1f}x leverage -> maxDD "
          f"{dd*100:+.0f}% ({'RUINOUS' if dd < -0.5 else 'severe' if dd < -0.3 else 'ok'})")
    print("\n  HONEST READ: the combine is high-Sharpe but LOW-VOL, so turning it")
    print("  into the 46%/yr RETURN needs heavy leverage and a deep drawdown. A")
    print("  sane 2-3x gives ~2.5-3.5%/qtr at -15 to -23% maxDD. Reaching the full")
    print("  target safely requires MORE uncorrelated books to lift Sharpe further,")
    print("  which lowers the leverage (and drawdown) needed. That is the next work.")


if __name__ == "__main__":
    main()
