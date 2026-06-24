"""
Attack the Sharpe ceiling with the ONLY mechanical lever left: combine two
lowly-correlated asset-class books. NEXT_STEPS.md verbatim:

  "Pull bond (TLT/IEF), commodity (GLD/DBC), and FX (UUP) ETFs and run the
   same trend/momentum logic, then combine with the equity book. Low
   correlation between two ~0.94-Sharpe books raises the COMBINED Sharpe —
   the one mechanical way to lift it without leverage."

Method:
  1. Pull TLT, IEF, GLD, DBC, UUP daily prices from yfinance (auto_adjust=False)
     over the same 2006-2023 window as the equity composite.
  2. For each non-equity ETF, compute a simple time-series momentum signal
     (12-1 month momentum, binary >=0 long/cash) — the classic Asness/Moskowitz
     TSMOM — and report each book's Sharpe and the correlation matrix across books.
  3. Combine 50/50 equity composite + each non-equity book; report combined Sharpe.
     Combined Sharpe = lower only if correlation >1; if books are uncorrelated
     and similar Sharpe, combined Sharpe rises by sqrt(2) (~1.4x).
  4. Bar: combined Sharpe > 0.94 (the equity composite Sharpe).

Outputs to data/multi_asset_report.txt via stdout.
"""
from __future__ import annotations
import os
os.environ.setdefault('FNSPID_DIR', 'FNSPID')
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

from qtrading import composite_strategy as cs   # equity composite sector book
from qtrading import fnspid

START, END = "2006-01-01", "2023-12-31"

# Non-equity asset-class ETFs (start dates vary — GLD 2004, TLT 2002, DBC 2006,
# UUP 2007; we use the common overlap with the equity book).
NONEQ = ["TLT", "IEF", "GLD", "DBC", "UUP"]


def _pull_yf(tickers, start, end):
    """Pull daily OHLC from yfinance, return dict {ticker: adjusted close Series}."""
    today = datetime.today()
    # Pull from 2y before start to seed lookbacks.
    s = (datetime.strptime(start, "%Y-%m-%d") - timedelta(days=800)).strftime("%Y-%m-%d")
    e = end
    df = yf.download(tickers, start=s, end=e,
                     group_by='column', auto_adjust=False,
                     actions=False, progress=False)
    out = {}
    if df.empty:
        return out
    for t in tickers:
        try:
            sub = df.xs(t, axis=1, level=1)
            out[t] = sub["Adj Close"].dropna() if "Adj Close" in sub.columns else sub["Close"].dropna()
        except Exception:
            pass
    return out


def tsmom_book(prices: pd.Series, lookback=12, cost_bps=3):
    """Time-series momentum: long when 12-1 month return >=0 else cash.
    Rebalanced monthly. Returns monthly return Series."""
    me = prices.resample("ME").last()
    mom = me.shift(1) / me.shift(lookback) - 1
    pos = (mom >= 0).astype(float)
    mret = me.pct_change()
    strat = pos.shift(1) * mret  # position decided at end of prior month
    strat = strat - pos.diff().abs() * (cost_bps / 10000.0)
    return strat.dropna()


def trend_book(prices: pd.Series, ma=200, cost_bps=3):
    """200-day trend filter: long when price >=200d MA else cash."""
    ma_s = prices.rolling(ma).mean()
    pos = (prices >= ma_s).astype(float)
    daily_ret = prices.pct_change()
    strat = pos.shift(1) * daily_ret
    # Convert to monthly (resample end-of-month)
    mret = strat.resample("ME").apply(lambda x: (1 + x).prod() - 1, raw=False).dropna()
    return mret


def _equity_composite_monthly_returns(start, end):
    """Re-run the equity composite and return monthly return Series aligned
    to the same calendar as the non-equity books."""
    sig, me = cs.composite_signal(start, end)
    mret = me.pct_change()
    spy = fnspid.load_prices("SPY", adjusted=True)
    sc = spy.loc[(spy.index >= start) & (spy.index <= end), "Close"]
    spm = sc.resample("ME").last()
    sma = sc.rolling(200).mean().resample("ME").last()
    cost_bps = 3
    top = 3
    c = cost_bps / 10000.0
    rr, prev = [], set()
    for i in range(1, len(me)):
        if pd.notna(sma.iloc[i - 1]) and spm.iloc[i - 1] < sma.iloc[i - 1]:
            picks = []
        else:
            s = sig.iloc[i - 1].dropna()
            picks = list(s.sort_values(ascending=False).head(top).index)
        ret = mret.iloc[i][picks].mean() if picks else 0.0
        ret -= len(set(picks) ^ prev) / top * c
        prev = set(picks)
        rr.append(ret)
    return pd.Series(rr, index=me.index[1:]).dropna()


def _sharpe(r):
    if r.std() == 0 or len(r) < 2:
        return 0.0
    return float(r.mean() * 12 / (r.std() * np.sqrt(12)))


def _cagr(r):
    if len(r) < 1 or (1 + r).prod() <= 0:
        return 0.0
    return float(((1 + r).prod()) ** (12 / len(r)) - 1)


def _maxdd(r):
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min() * 100)


def combine(r1, r2, w1=0.5, w2=0.5):
    """Equal-weight (or w1/w2) combine two monthly return series."""
    df = pd.concat([r1, r2], axis=1, join="inner").dropna()
    if len(df) < 12:
        return None
    return df.iloc[:, 0] * w1 + df.iloc[:, 1] * w2


def run():
    print("=" * 70)
    print("MULTI-ASSET BOOK: equity composite + non-equity asset classes")
    print(f"Window: {START} to {END}")
    print("=" * 70)

    # --- equity composite monthly returns ---
    print("\n[A] Equity composite (sector momentum, 10 SPDR ETFs, top-3, SPY trend filter)")
    eq_ret = _equity_composite_monthly_returns(START, END)
    print(f"    n_months={len(eq_ret)}  CAGR={_cagr(eq_ret)*100:+.1f}%  "
          f"Sharpe={_sharpe(eq_ret):.2f}  maxDD={_maxdd(eq_ret):.1f}%")

    # --- non-equity books ---
    print(f"\n[B] Non-equity asset-class ETFs: {NONEQ}")
    px = _pull_yf(NONEQ, START, END)
    lens = ', '.join(f"{t}:{len(s)}" for t, s in px.items())
    print(f"    Pulled {len(px)} series, lengths: {lens}")

    # Build monthly return books: TSMOM (12-1 mom) on each
    books = {"equity_composite": eq_ret}
    print("\n    Per-book monthly metrics (long/cash TSMOM, 12-1 mom, 3bps cost):")
    print(f"    {'Book':<22} {'Sharpe':>8} {'CAGR':>9} {'maxDD':>9} {'n':>5}")
    print(f"    {'equity_composite':<22} {_sharpe(eq_ret):>8.2f} "
          f"{_cagr(eq_ret)*100:>+8.1f}% {_maxdd(eq_ret):>8.1f}% {len(eq_ret):>5}")

    noneq_monthly = {}
    for t, s in px.items():
        s = s.dropna()
        if len(s) < 500:
            print(f"    {t:<22}  -- too short ({len(s)} obs), skipped")
            continue
        # Restrict to backtest window for fair comparison
        s = s.loc[(s.index >= pd.Timestamp(START)) & (s.index <= pd.Timestamp(END))]
        r = tsmom_book(s, lookback=12, cost_bps=3)
        noneq_monthly[t] = r
        books[t] = r
        print(f"    {t:<22} {_sharpe(r):>8.2f} "
              f"{_cagr(r)*100:>+8.1f}% {_maxdd(r):>8.1f}% {len(r):>5}")

    # --- correlation matrix ---
    print("\n[C] Monthly return correlation matrix (all books, common dates):")
    df = pd.DataFrame(books)
    corr = df.corr().round(2)
    print(corr.to_string())

    # --- 50/50 combines ---
    print("\n[D] 50/50 combines: equity composite X non-equity book")
    print(f"    {'Combine':<35} {'Sharpe':>8} {'CAGR':>9} {'maxDD':>9} {'%>eq':>6}")
    for t, r in noneq_monthly.items():
        comb = combine(eq_ret, r, 0.5, 0.5)
        if comb is None:
            continue
        sh_c = _sharpe(comb)
        print(f"    {'equity + ' + t:<35} {sh_c:>8.2f} "
              f"{_cagr(comb)*100:>+8.1f}% {_maxdd(comb):>8.1f}% "
              f"{(sh_c > _sharpe(eq_ret) and 'YES' or '---'):>6}")

    # --- optimal-weight combines (numeric search) ---
    print("\n[E] Optimal weight (w_eq) on combine (maximize Sharpe):")
    print(f"    {'Combine':<35} {'w_eq':>6} {'Sharpe':>8} {'CAGR':>9} {'maxDD':>9}")
    best = {"label": None, "sharpe": _sharpe(eq_ret), "w_eq": 1.0, "ret": eq_ret}
    for t, r in noneq_monthly.items():
        best_sh = -1
        best_w = 1.0
        best_ret = None
        for w in np.linspace(0.0, 1.0, 21):
            comb = combine(eq_ret, r, w, 1 - w)
            if comb is None:
                continue
            sh = _sharpe(comb)
            if sh > best_sh:
                best_sh = sh
                best_w = w
                best_ret = comb
        if best_ret is None:
            continue
        print(f"    {'equity + ' + t:<35} {best_w:>6.2f} {best_sh:>8.2f} "
              f"{_cagr(best_ret)*100:>+8.1f}% {_maxdd(best_ret):>8.1f}%")
        if best_sh > best["sharpe"]:
            best = {"label": "equity + " + t, "sharpe": best_sh, "w_eq": best_w, "ret": best_ret}

    # --- multi-book combine (all non-equity books together with equity) ---
    print("\n[F] Multi-book combine (equity + ALL non-equity books, inverse-vol weights)")
    vol = pd.DataFrame({k: v.std() for k, v in books.items() if len(v)}, index=[0]).T
    inv_vol_w = (1.0 / vol[0]) / (1.0 / vol[0]).sum()
    joined = pd.DataFrame(books).dropna()
    if len(joined) >= 12 and len(joined.columns) > 1:
        weights = inv_vol_w.reindex(joined.columns).fillna(0).values
        multi = (joined * weights).sum(axis=1)
        sh_m = _sharpe(multi)
        print(f"    n_months={len(multi)}  weights (inv-vol):")
        for col, w in zip(joined.columns, weights):
            print(f"      {col:<22} {w:.3f}")
        print(f"    Multi-book Sharpe={sh_m:.2f}  CAGR={_cagr(multi)*100:+.1f}%  "
              f"maxDD={_maxdd(multi):.1f}%")
        print(f"    vs equity-only Sharpe={_sharpe(eq_ret):.2f}  "
              f"bar beat: {(sh_m > 0.94 and 'YES — clears the 0.94 bar' or 'NO — does not clear 0.94 bar')}")

    print("\n" + "=" * 70)
    print("VERDICT:")
    print(f"  best single combined book: {best['label']}")
    print(f"  best combined Sharpe: {best['sharpe']:.2f}  (w_eq={best['w_eq']:.2f})")
    print(f"  equity-only Sharpe:  {_sharpe(eq_ret):.2f}")
    print(f"  Bar (0.94): {'CLEARED' if best['sharpe'] > 0.94 else 'NOT CLEARED'}")
    print("=" * 70)


if __name__ == "__main__":
    run()
