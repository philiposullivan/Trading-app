"""
TASK 4 — Walk-forward verification of the diversified multi-asset book.

The previous combine used hindsight (constant 50/50 weights, or a one-shot
inverse-vol weight across the whole window). That flatters the Sharpe because
inverse-vol weights are computed with all the data. This script is honest:

At each monthly rebalance date t:
  1. Take the trailing 36 months of each book's returns (data only up to t).
  2. Compute the per-book volatility from that trailing window.
  3. Set the weight of each book proportional to 1/vol (inverse-vol weighting).
     No expected-return estimation — that would be hindsight.
  4. Apply those weights NEXT month (t+1).
  5. Walk forward to the end of the sample and report the realised Sharpe and DD.

We also test (a) equal-weight (robust, no estimation), (b) inverse-vol with
trailing window, (c) min-variance with trailing covariance (Markowitz on the
trailing window, shrinkage 0.5 toward diagonal for stability).

Bars:
  - In-sample (full-window) inverse-vol: ~0.78 (from STEP 11).
  - OOS (2022-2026) full-window inverse-vol: ~0.98 (from STEP 11b).
  - If walk-forward comes in materially below 0.78, the 1.0 Sharpe was a
    hindsight artifact. If it comes in near or above 0.9, it is genuinely
    robust.
"""
from __future__ import annotations
import os
# FORCE FNSPID archive (1999-2023) — must be set BEFORE importing config via
# second_asset_class. The PowerShell session env sometimes leaks to
# data/sector_history (only 2021+ data) which would silently break the
# equity composite's 2006-2023 lookback.
os.environ['FNSPID_DIR'] = 'FNSPID'
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from qtrading import second_asset_class as sac

START, END = "2006-01-01", "2023-12-31"
TRAIL = 36  # months for estimation window


def _build_all_books(start, end):
    """Return monthly return DataFrame, columns = each book."""
    eq_ret = sac._equity_composite_monthly_returns(start, end)
    px = sac._pull_yf(sac.NONEQ, start, end)
    books = {"equity_composite": eq_ret}
    for t, s in px.items():
        s = s.dropna()
        if len(s) < 500:
            continue
        s = s.loc[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
        r = sac.tsmom_book(s, lookback=12, cost_bps=3)
        books[t] = r
    df = pd.DataFrame(books)
    return df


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


def walk_forward_weights(returns_df: pd.DataFrame, method: str = "inv_vol",
                         trail: int = TRAIL):
    """Walk-forward assignment of weights at each rebalance.

    methods:
      - equal: 1/N, no estimation
      - inv_vol: weights proportional to 1/trailing_vol
      - min_var: trailing min-variance (shrinkage 0.5)

    Returns the realised monthly return Series of the combined book.
    """
    df = returns_df.dropna(how="all").sort_index()
    n = df.shape[1]
    out_rets = []
    out_weights = []
    # Start at index = trail (we need 'trail' months of history)
    for i in range(trail, len(df)):
        window = df.iloc[i - trail:i].dropna(axis=1, how="any")
        if window.shape[1] < 2:
            # Not enough books with full history -> equal weight on those present
            available = df.iloc[i].dropna()
            if len(available) == 0:
                out_rets.append(0.0)
                out_weights.append({})
                continue
            w = pd.Series(1.0 / len(available), index=available.index)
        else:
            if method == "equal":
                w = pd.Series(1.0 / window.shape[1], index=window.columns)
            elif method == "inv_vol":
                vols = window.std()
                w = (1.0 / vols) / (1.0 / vols).sum()
                w = w.replace([np.inf, -np.inf], np.nan).dropna()
                if len(w) == 0:
                    w = pd.Series(1.0 / window.shape[1], index=window.columns)
                else:
                    w = w / w.sum()
            elif method == "min_var":
                cov = window.cov().values
                # Shrink toward diagonal for stability
                diag = np.diag(np.diag(cov))
                cov_shrunk = 0.5 * cov + 0.5 * diag
                try:
                    inv = np.linalg.pinv(cov_shrunk)
                    ones = np.ones(cov_shrunk.shape[0])
                    w_raw = inv @ ones
                    w_raw = np.maximum(w_raw, 1e-8)  # long-only
                    w = pd.Series(w_raw / w_raw.sum(), index=window.columns)
                except Exception:
                    w = pd.Series(1.0 / window.shape[1], index=window.columns)
            else:
                raise ValueError(f"unknown method {method}")
        # Realised return next month, using only the books present at decision time
        nxt = df.iloc[i].reindex(w.index).dropna()
        if len(nxt) == 0:
            out_rets.append(0.0)
            out_weights.append({})
            continue
        w = w.reindex(nxt.index)
        w = w / w.sum()
        out_rets.append(float((nxt * w).sum()))
        out_weights.append(dict(w.round(4)))
    return pd.Series(out_rets, index=df.index[trail:])


def run():
    print("=" * 72)
    print("TASK 4 — WALK-FORWARD MULTI-ASSET VERIFICATION")
    print(f"  Window: {START} to {END}")
    print(f"  Trail: {TRAIL}m   Start trading at month {TRAIL+1}")
    print("=" * 72)

    df = _build_all_books(START, END)
    # Align columns to preserve order
    print(f"\n[A] Books loaded (monthly returns, n_months={len(df)})")
    print(f"    {'Book':<22} {'Sharpe':>8} {'CAGR':>9} {'maxDD':>9} {'n':>5}")
    print(f"    {'-' * 60}")
    for col in df.columns:
        s = df[col].dropna()
        if len(s) < 12:
            continue
        print(f"    {col:<22} {_sharpe(s):>8.2f} "
              f"{_cagr(s)*100:>+8.1f}% {_maxdd(s):>8.1f}% {len(s):>5}")

    # --- Baseline: full-window inverse-vol (this is the STEP 11 method) ---
    print("\n[B] Baseline: full-window inverse-vol (STEP 11 method) — for comparison")
    voll = df.std()
    voll = voll.replace(0, np.nan).dropna()
    w_full = (1.0 / voll) / (1.0 / voll).sum()
    base = (df[w_full.index] * w_full).sum(axis=1).dropna()
    print(f"    Sharpe={_sharpe(base):.2f}  CAGR={_cagr(base)*100:+.1f}%  "
          f"maxDD={_maxdd(base):.1f}%  n={len(base)}")
    print(f"    full-window weights: {dict(w_full.round(3))}")

    # --- Walk-forward tests ---
    print(f"\n[C] Walk-forward (trail={TRAIL}m, NO hindsight in weights)")
    for method in ["equal", "inv_vol", "min_var"]:
        r = walk_forward_weights(df, method=method, trail=TRAIL)
        sh, cg, dd = _sharpe(r), _cagr(r), _maxdd(r)
        # Same window as baseline for fair comparison
        r_aligned = r.reindex(base.index).dropna()
        sh_a = _sharpe(r_aligned)
        bar = "CLEARS" if sh_a > 0.94 else "below 0.94"
        print(f"    method={method:<10}  Sharpe={sh:>6.2f}  "
              f"CAGR={cg*100:>+6.1f}%  maxDD={dd:>7.1f}%  n={len(r):>4}  "
              f"(aligned: Sharpe={sh_a:.2f}  {bar})")

    # --- Final compare ---
    print("\n[D] HONEST VERDICT for the multi-asset book")
    base_sh = _sharpe(base)
    wf_eq = walk_forward_weights(df, "equal", TRAIL).reindex(base.index).dropna()
    wf_iv = walk_forward_weights(df, "inv_vol", TRAIL).reindex(base.index).dropna()
    wf_mv = walk_forward_weights(df, "min_var", TRAIL).reindex(base.index).dropna()
    print(f"    Method               Sharpe  CAGR    maxDD")
    print(f"    full-window inv_vol  {base_sh:>6.2f}  {_cagr(base)*100:>+6.1f}%  {_maxdd(base):>6.1f}%  (STEP 11 method)")
    print(f"    walk-forward equal   {_sharpe(wf_eq):>6.2f}  {_cagr(wf_eq)*100:>+6.1f}%  {_maxdd(wf_eq):>6.1f}%")
    print(f"    walk-forward inv_vol {_sharpe(wf_iv):>6.2f}  {_cagr(wf_iv)*100:>+6.1f}%  {_maxdd(wf_iv):>6.1f}%")
    print(f"    walk-forward min_var {_sharpe(wf_mv):>6.2f}  {_cagr(wf_mv)*100:>+6.1f}%  {_maxdd(wf_mv):>6.1f}%")
    print(f"\n    Bar (0.94): walk-forward inv_vol is "
          f"{'CLEARED' if _sharpe(wf_iv) > 0.94 else 'NOT CLEARED'} at "
          f"Sharpe {_sharpe(wf_iv):.2f}.")
    print(f"    Verdict: the previously-claimed ~1.0 multi-asset Sharpe was "
          f"{'GENUINE (walk-forward confirms)' if _sharpe(wf_iv) > 0.90 else 'a HINDSIGHT ARTEFACT (walk-forward below 0.9)'}.")
    print("=" * 72)


if __name__ == "__main__":
    run()
