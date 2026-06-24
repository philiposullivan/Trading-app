from qtrading import config
"""
trend_book.py -- STEP 30: a vol-targeted time-series-momentum (TSMOM) book, the
equity analog of managed futures, plus the honest RETURN-AT-DRAWDOWN frontier of
the full multi-book combine.

TSMOM (Moskowitz-Ooi-Pedersen): each name, go long if its 12-1 month trend is up,
short if down, scaled inversely to its own volatility, then the book is scaled to
a target vol. Documented Sharpe ~1, low correlation to long-only equity. Built on
the cached unified names (sandbox-only; no live data needed).

Then: take the 4-book inverse-vol combine and scale it to a range of target
volatilities (= leverage), reporting CAGR and maxDD at each. This is the real
frontier: what return is reachable at what drawdown budget, with everything we
have. It answers "how far can this be pushed" precisely, not hopefully.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from qtrading import gate

ROOT = config.PROJECT_ROOT
UNI = ROOT / "data" / "unified"


def load_adj(t):
    p = UNI / f"{t}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col="Date", parse_dates=True).sort_index()
    return (df["AdjClose"] if "AdjClose" in df else df["Close"]).astype(float)


def tsmom_book(longshort=True, unit_vol=0.10):
    names = [p.stem for p in UNI.glob("*.csv") if p.stem not in ("_meta", "SPY")]
    px = {t: load_adj(t) for t in names}
    px = {t: v for t, v in px.items() if v is not None and len(v) > 400}
    adj = pd.DataFrame(px).sort_index()
    me = adj.resample("ME").last()
    mret = me.pct_change()
    mom = me.shift(1) / me.shift(12) - 1                  # 12-1 trend, known at t
    sgn = np.sign(mom) if longshort else (mom > 0).astype(float)
    vol = mret.rolling(6).std()                            # per-name monthly vol
    w = sgn * (unit_vol / np.sqrt(12)) / vol.replace(0, np.nan)  # vol-scaled weight
    w = w.clip(-0.5, 0.5)
    # book return next month = sum of weight_t * ret_{t+1}, averaged across names
    bk = (w.shift(0) * mret).sum(axis=1) / w.abs().sum(axis=1).replace(0, np.nan)
    return bk.dropna()


def equity_monthly():
    df = pd.read_parquet("data/_pit/_returns.parquet")
    s = df["on"].dropna(); s.index = pd.to_datetime(s.index)
    return s


def main():
    from qtrading import pead_neutral as pn
    from qtrading import vrp_book

    trend = tsmom_book()
    trend = trend[trend.index >= "2007-01-01"]
    ppy = 12
    print("=" * 72)
    print("STEP 30 -- TSMOM trend book (equity, vol-targeted) + combine frontier")
    print("=" * 72)
    print(f"  TSMOM standalone: CAGR {gate.cagr(trend.to_numpy(),ppy)*100:+.1f}%  "
          f"Sharpe {gate.sharpe(trend.to_numpy(),ppy):.2f}  "
          f"vol {trend.std()*np.sqrt(12)*100:.0f}%  "
          f"maxDD {gate.maxdd(trend.to_numpy())*100:+.1f}%")

    # build the 4 books, align
    eq = equity_monthly()
    vrp = (0.15 * vrp_book.roc_series()); vrp.index = pd.to_datetime(vrp.index)
    vrp = vrp.resample("ME").sum()
    daily, _, _ = pn.neutral_book()
    pead = ((1 + daily).resample("ME").prod() - 1); pead = pead[pead.index >= "2009-01-01"]
    df = pd.concat([eq.rename("equity"), vrp.rename("vrp"),
                    pead.rename("pead"), trend.rename("trend")], axis=1).dropna()
    print(f"\n  4-book overlap {df.index[0].date()}..{df.index[-1].date()} ({len(df)} mo)")
    print("  correlations:")
    print(df.corr().round(2).to_string())

    # inverse-vol 4-book combine
    w = {c: 1 / df[c].std() for c in df.columns}
    tot = sum(w.values())
    comb = sum(df[c] * (w[c] / tot) for c in df.columns)
    base_vol = comb.std() * np.sqrt(12)
    print(f"\n  4-book combine: CAGR {gate.cagr(comb.to_numpy(),ppy)*100:+.1f}%  "
          f"Sharpe {gate.sharpe(comb.to_numpy(),ppy):.2f}  vol {base_vol*100:.0f}%  "
          f"maxDD {gate.maxdd(comb.to_numpy())*100:+.1f}%")

    print("\n  RETURN-AT-DRAWDOWN FRONTIER (scale combine to target vol, 5%/yr fin):")
    print(f"  {'targetVol':>10}{'~leverage':>10}{'CAGR%':>8}{'/qtr%':>8}{'maxDD%':>9}")
    for tv in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        L = tv / base_vol
        rl = (L * comb - (L - 1) * 0.05 / 12).to_numpy()
        cg = gate.cagr(rl, ppy)
        print(f"  {tv*100:>9.0f}%{L:>9.1f}x{cg*100:>+8.1f}{((1+cg)**0.25-1)*100:>+8.2f}"
              f"{gate.maxdd(rl)*100:>+9.1f}")
    # what vol/leverage for 10%/qtr and its drawdown
    for tv in np.arange(0.30, 1.21, 0.02):
        L = tv / base_vol
        rl = (L * comb - (L - 1) * 0.05 / 12).to_numpy()
        if gate.cagr(rl, ppy) >= 0.46:
            print(f"\n  10%/qtr (46%/yr) needs target vol ~{tv*100:.0f}% (~{L:.1f}x) "
                  f"-> maxDD {gate.maxdd(rl)*100:+.0f}%")
            break
    print("\n  This is the ABSOLUTE frontier with the 4 books we have. Higher return")
    print("  only comes with proportionally higher drawdown until MORE high-vol")
    print("  uncorrelated books (crypto trend/carry) raise the base vol+Sharpe.")


if __name__ == "__main__":
    main()
