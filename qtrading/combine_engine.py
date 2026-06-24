"""
combine_engine.py -- the core mechanism of ROADMAP_10PCT.md, in code.

The target is reached by COMBINING uncorrelated books, not by one signal. The
identity that does the work: for two books with Sharpes S1,S2 and correlation
rho, the best combined Sharpe is

    S_comb = sqrt( (S1^2 + S2^2 - 2*rho*S1*S2) / (1 - rho^2) )

which for low rho is ~sqrt(S1^2+S2^2), i.e. diversification MANUFACTURES Sharpe
that no single book has. This file proves the lift on the two REAL, gate-passed
books we have so far:
  - equity book  : PIT composite + 200d-MA overlay (STEP 20), monthly returns.
  - VRP harvest  : sized vol-premium book (vrp_book.py), monthly returns.

Then it gates the combined stream. As more shots pass their gate, drop them in
here the same way; the combined Sharpe climbs with each uncorrelated addition.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from qtrading import gate
from qtrading import vrp_book


def equity_book_monthly():
    df = pd.read_parquet("data/_pit/_returns.parquet")
    s = df["on"].dropna()
    s.index = pd.to_datetime(s.index)
    return s.rename("equity")


def vrp_book_monthly(f=0.15):
    roc = vrp_book.roc_series()
    r = (f * roc).rename("vrp")
    r.index = pd.to_datetime(r.index)
    return r.resample("ME").sum()


def opt_weight(S1, S2, rho):
    """Sharpe-maximising weight on book 1 (long-only, clipped to [0,1])."""
    num = S1 - rho * S2
    den = S1 + S2 - 2 * rho * S2  # not used directly; do a small grid instead
    ws = np.linspace(0, 1, 101)
    best_w, best = 0.5, -1e9
    return ws


def combined_sharpe_formula(S1, S2, rho):
    denom = 1 - rho ** 2
    if denom <= 0:
        return max(S1, S2)
    return np.sqrt(max(0.0, (S1 ** 2 + S2 ** 2 - 2 * rho * S1 * S2) / denom))


def main():
    eq = equity_book_monthly()
    vr = vrp_book_monthly()
    df = pd.concat([eq, vr], axis=1).dropna()
    ppy = 12
    print("=" * 70)
    print("COMBINATION ENGINE -- equity book + VRP harvest (real, gate-passed)")
    print("=" * 70)
    print(f"  overlap: {df.index[0].date()}..{df.index[-1].date()}  ({len(df)} months)")

    S1 = gate.sharpe(df["equity"].to_numpy(), ppy)
    S2 = gate.sharpe(df["vrp"].to_numpy(), ppy)
    rho = float(df["equity"].corr(df["vrp"]))
    print(f"\n  standalone Sharpes : equity {S1:.2f}   VRP {S2:.2f}")
    print(f"  correlation rho    : {rho:+.2f}")
    print(f"  theory: best combined Sharpe ~= {combined_sharpe_formula(S1, S2, rho):.2f}")

    # weighting schemes
    schemes = {}
    schemes["50/50"] = 0.5 * df["equity"] + 0.5 * df["vrp"]
    iv1, iv2 = 1 / df["equity"].std(), 1 / df["vrp"].std()
    w = iv1 / (iv1 + iv2)
    schemes["inverse-vol"] = w * df["equity"] + (1 - w) * df["vrp"]
    # Sharpe-optimal long-only weight by grid search
    best_w, best_s = 0.5, -1e9
    for ww in np.linspace(0, 1, 101):
        c = ww * df["equity"] + (1 - ww) * df["vrp"]
        s = gate.sharpe(c.to_numpy(), ppy)
        if s > best_s:
            best_s, best_w = s, ww
    schemes[f"opt (w_eq={best_w:.2f})"] = best_w * df["equity"] + (1 - best_w) * df["vrp"]

    print(f"\n  {'scheme':<18}{'CAGR%':>8}{'Sharpe':>8}{'maxDD%':>8}  vs best standalone")
    base = max(S1, S2)
    for name, c in schemes.items():
        r = c.to_numpy()
        lift = gate.sharpe(r, ppy) - base
        print(f"  {name:<18}{gate.cagr(r,ppy)*100:>+8.1f}{gate.sharpe(r,ppy):>8.2f}"
              f"{gate.maxdd(r)*100:>+8.1f}  {lift:+.2f} Sharpe")

    print("\n  Gate on the inverse-vol combined book:")
    gate.book_gate(schemes["inverse-vol"].to_numpy(), ppy=ppy,
                   benchmark=df["equity"].to_numpy(), name="equity+VRP combine")

    print("\n  READ: this is the engine. Two books -> a combined Sharpe above either")
    print("  alone whenever rho is low. Each NEW gate-passing shot (crypto carry,")
    print("  options-IV, PEAD, ...) dropped in here pushes the combined Sharpe up,")
    print("  and vol-targeting + modest leverage then scales it toward the target.")


if __name__ == "__main__":
    main()
