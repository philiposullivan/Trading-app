"""
options_ic.py -- honest information-coefficient harness for option signals.

Same discipline the rest of the project uses (STEP 16 / STEP 17):
  - Spearman RANK IC, cross-sectional, per rebalance date (immune to outliers
    and to the reverse-split data errors that wrecked the dollar backtests).
  - forward return is strictly AFTER the signal date (no lookahead).
  - report mean IC, IR (=mean/se), t-stat, AND a bootstrap 90% CI so a number is
    never believed on a point estimate alone.
  - the bar to clear is the project's own +0.035 PIT single-name composite IC;
    the ceiling seen anywhere in this data is ~0.08.

Input panel: long DataFrame with columns
    date, ticker, <signal columns...>, fwd_ret
where fwd_ret is the forward H-day (or 1-month) return measured from `date`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qtrading.options_signals import SIGNAL_SIGN

BAR_PIT = 0.035     # project's honest single-name composite IC (STEP 16)
CEILING = 0.080     # best IC seen anywhere in this data


def cross_sectional_ic(panel: pd.DataFrame, signal: str,
                       fwd: str = "fwd_ret", min_names: int = 15) -> pd.Series:
    """Per-date Spearman IC of `signal` vs `fwd`. Returns a Series indexed by date."""
    out = {}
    for d, g in panel.dropna(subset=[signal, fwd]).groupby("date"):
        if len(g) < min_names:
            continue
        ic, _ = spearmanr(g[signal], g[fwd])
        if np.isfinite(ic):
            out[d] = ic
    return pd.Series(out).sort_index()


def summarize(ic: pd.Series, n_boot: int = 5000, seed: int = 7) -> dict:
    """Mean IC, IR, t-stat, and bootstrap 90% CI of the mean IC."""
    x = ic.to_numpy(float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return dict(n=n, mean=np.nan, ir=np.nan, t=np.nan, lo=np.nan, hi=np.nan)
    mean = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    rng = np.random.default_rng(seed)
    boots = np.array([x[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return dict(n=n, mean=float(mean), ir=float(mean / x.std(ddof=1)),
                t=float(mean / se),
                lo=float(np.quantile(boots, 0.05)),
                hi=float(np.quantile(boots, 0.95)))


def evaluate(panel: pd.DataFrame, signals: list[str], fwd: str = "fwd_ret") -> pd.DataFrame:
    """Score every signal, plus a sign-oriented equal-weight composite.
    Returns a tidy results table sorted by |mean IC|."""
    rows = []
    for s in signals:
        ic = cross_sectional_ic(panel, s, fwd)
        st = summarize(ic)
        st["signal"] = s
        rows.append(st)

    # sign-oriented z-composite of the available signals
    comp = panel.copy()
    parts = []
    for s in signals:
        z = comp.groupby("date")[s].transform(lambda v: (v - v.mean()) / (v.std() + 1e-9))
        parts.append(SIGNAL_SIGN.get(s, 1) * z)
    comp["composite"] = np.nanmean(np.vstack([p.to_numpy() for p in parts]), axis=0)
    ic = cross_sectional_ic(comp, "composite", fwd)
    st = summarize(ic); st["signal"] = "COMPOSITE"
    rows.append(st)

    df = pd.DataFrame(rows)[["signal", "n", "mean", "ir", "t", "lo", "hi"]]
    df["abs"] = df["mean"].abs()
    df = df.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)
    return df


def verdict_line(row) -> str:
    m, lo, hi = row["mean"], row["lo"], row["hi"]
    sig = "0 in CI -> NOT significant" if (lo <= 0 <= hi) else "significant"
    if abs(m) >= CEILING and not (lo <= 0 <= hi):
        grade = "CLEARS the 0.08 ceiling"
    elif abs(m) >= BAR_PIT and not (lo <= 0 <= hi):
        grade = "beats the +0.035 bar"
    else:
        grade = "below the +0.035 bar"
    return f"{grade}; {sig}"


def report(panel: pd.DataFrame, signals: list[str], fwd: str = "fwd_ret") -> pd.DataFrame:
    df = evaluate(panel, signals, fwd)
    print(f"{'signal':<12}{'n':>5}{'meanIC':>9}{'IR':>7}{'t':>7}"
          f"{'CI_lo':>8}{'CI_hi':>8}  verdict")
    for _, r in df.iterrows():
        print(f"{r['signal']:<12}{int(r['n']):>5}{r['mean']:>+9.4f}{r['ir']:>+7.2f}"
              f"{r['t']:>+7.2f}{r['lo']:>+8.4f}{r['hi']:>+8.4f}  {verdict_line(r)}")
    return df


# --------------------------------------------------------------------------- #
# synthetic recovery test: plant a known IC, confirm the harness finds it
# --------------------------------------------------------------------------- #
def _selftest():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2020-01-31", periods=48, freq="ME")
    tickers = [f"T{i:02d}" for i in range(40)]
    rows = []
    for d in dates:
        sig = rng.normal(size=len(tickers))
        # forward return = 0.04*rank-signal + noise  -> true IC ~ small positive
        noise = rng.normal(scale=1.0, size=len(tickers))
        fwd = 0.15 * sig + noise
        for tk, sv, fv in zip(tickers, sig, fwd):
            rows.append(dict(date=d, ticker=tk, planted=sv, junk=rng.normal(),
                             fwd_ret=fv))
    panel = pd.DataFrame(rows)
    print("synthetic IC recovery (planted signal vs pure-noise control):")
    df = report(panel, ["planted", "junk"])
    planted = df[df.signal == "planted"].iloc[0]
    junk = df[df.signal == "junk"].iloc[0]
    assert planted["mean"] > 0.05 and planted["lo"] > 0, "should recover planted IC"
    assert junk["lo"] <= 0 <= junk["hi"], "junk must be insignificant"
    print("OK: harness recovers real IC and rejects noise")


if __name__ == "__main__":
    _selftest()
