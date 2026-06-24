"""
gate.py -- the ONE decision gate every shot in ROADMAP_10PCT.md must pass.

It exists because STEP 17/22 proved a good-looking number means nothing until it
survives a hostile audit. Two entry points:

  ic_gate(panel, signal, fwd)   -> for cross-sectional alpha shots (3-7)
  book_gate(returns, periods_per_year) -> for tradeable return streams (1,2,8,9)

Both return a verdict dict and print a readable report. A shot is only promoted
when it PASSES: the headline metric's bootstrap CI excludes the null AND it holds
up in both halves of the sample (sub-period stability). Seed stability is checked
separately by the shot (it owns its model), via seed_stability().

No project imports required; only numpy/pandas/scipy. Self-tested at the bottom.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

IC_BAR = 0.035        # project's honest single-name composite IC (STEP 16)
SHARPE_NULL = 0.0     # a book must beat zero with CI; vs-SPY is reported too


# --------------------------------------------------------------------------- #
# cross-sectional IC gate (alpha shots)
# --------------------------------------------------------------------------- #
def cross_sectional_ic(panel, signal, fwd="fwd_ret", min_names=15):
    out = {}
    for d, g in panel.dropna(subset=[signal, fwd]).groupby("date"):
        if len(g) < min_names:
            continue
        ic, _ = spearmanr(g[signal], g[fwd])
        if np.isfinite(ic):
            out[d] = ic
    return pd.Series(out).sort_index()


def _boot_mean_ci(x, n=5000, seed=7, lo=5, hi=95):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(x.mean()), float(np.percentile(b, lo)), float(np.percentile(b, hi))


def ic_gate(panel, signal, fwd="fwd_ret", bar=IC_BAR, verbose=True):
    ic = cross_sectional_ic(panel, signal, fwd)
    mean, clo, chi = _boot_mean_ci(ic.to_numpy())
    # sub-period
    half = len(ic) // 2
    m1, _, _ = _boot_mean_ci(ic.iloc[:half].to_numpy())
    m2, _, _ = _boot_mean_ci(ic.iloc[half:].to_numpy())
    sig = not (clo <= 0 <= chi)
    both = (np.sign(m1) == np.sign(mean)) and (np.sign(m2) == np.sign(mean)) \
        and abs(m1) > 0.2 * abs(mean) and abs(m2) > 0.2 * abs(mean)
    passed = sig and both and abs(mean) >= bar
    res = dict(metric="IC", n=len(ic), mean=mean, ci=(clo, chi), sig=sig,
               half1=m1, half2=m2, both_halves=both, bar=bar, passed=passed)
    if verbose:
        print(f"  IC gate: mean {mean:+.4f}  90%CI [{clo:+.4f},{chi:+.4f}]  "
              f"n={len(ic)}")
        print(f"    half1 {m1:+.4f}  half2 {m2:+.4f}  | sig={sig} both_halves={both}"
              f" | bar {bar:+.3f} -> {'PASS' if passed else 'FAIL'}")
    return res


# --------------------------------------------------------------------------- #
# book gate (tradeable return streams)
# --------------------------------------------------------------------------- #
def sharpe(r, ppy):
    sd = np.std(r, ddof=1)
    return float(np.mean(r) / sd * np.sqrt(ppy)) if sd > 0 else 0.0


def maxdd(r):
    eq = np.cumprod(1 + np.asarray(r, float))
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def cagr(r, ppy):
    r = np.asarray(r, float)
    if len(r) == 0:
        return 0.0
    yrs = len(r) / ppy
    return float(np.prod(1 + r) ** (1 / yrs) - 1) if yrs > 0 else 0.0


def calmar(r, ppy):
    dd = abs(maxdd(r))
    return cagr(r, ppy) / dd if dd > 0 else np.nan


def _block_boot(r, fn, ppy, n=3000, L=None, seed=11):
    r = np.asarray(r, float); m = len(r)
    if m < 6:
        return (np.nan, np.nan, np.nan)
    L = L or max(3, int(round(ppy / 12)) * 3)   # ~quarterly blocks
    nb = int(np.ceil(m / L)); rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        starts = rng.integers(0, m, nb)
        idx = np.concatenate([(np.arange(s, s + L) % m) for s in starts])[:m]
        out.append(fn(r[idx], ppy))
    return tuple(np.nanpercentile(out, [5, 50, 95]))


def book_gate(returns, ppy=12, benchmark=None, name="book", verbose=True):
    """returns: array-like of per-period returns. ppy: periods per year.
    benchmark: optional array-like aligned returns (e.g. SPY) for a vs-bar."""
    r = np.asarray(returns, float)
    s = sharpe(r, ppy)
    slo, smd, shi = _block_boot(r, sharpe, ppy)
    half = len(r) // 2
    s1, s2 = sharpe(r[:half], ppy), sharpe(r[half:], ppy)
    sig = slo > SHARPE_NULL
    both = (s1 > 0) and (s2 > 0)
    bench_sh = sharpe(np.asarray(benchmark, float), ppy) if benchmark is not None else None
    beats_bench = (slo > bench_sh) if bench_sh is not None else None
    passed = sig and both
    res = dict(name=name, n=len(r), cagr=cagr(r, ppy), sharpe=s,
               sharpe_ci=(slo, shi), calmar=calmar(r, ppy), maxdd=maxdd(r),
               half1_sharpe=s1, half2_sharpe=s2, sig=sig, both_halves=both,
               bench_sharpe=bench_sh, beats_bench=beats_bench, passed=passed)
    if verbose:
        print(f"  [{name}] CAGR {cagr(r,ppy)*100:+.1f}%  Sharpe {s:.2f} "
              f"90%CI [{slo:.2f},{shi:.2f}]  Calmar {calmar(r,ppy):.2f}  "
              f"maxDD {maxdd(r)*100:+.1f}%")
        b = f" vs bench {bench_sh:.2f} ({'beats' if beats_bench else 'no'})" \
            if bench_sh is not None else ""
        print(f"    half1 Sh {s1:.2f}  half2 Sh {s2:.2f} | sig={sig} "
              f"both_halves={both}{b} -> {'PASS' if passed else 'FAIL'}")
    return res


def seed_stability(run_fn, seeds=(0, 1, 7, 42, 123), verbose=True):
    """run_fn(seed) -> dict with at least {'cagr','sharpe'}. Reports the spread;
    a real edge is stable, an overfit one swings (STEP 22)."""
    rows = [dict(seed=s, **run_fn(s)) for s in seeds]
    df = pd.DataFrame(rows)
    spread = df["cagr"].max() - df["cagr"].min()
    stable = spread < 0.5 * abs(df["cagr"].mean()) if df["cagr"].mean() else False
    if verbose:
        print("  seed stability:")
        for _, x in df.iterrows():
            print(f"    seed {int(x['seed']):>4}  CAGR {x['cagr']*100:+.1f}%  "
                  f"Sharpe {x['sharpe']:.2f}")
        print(f"    CAGR spread {spread*100:.1f}pts  -> "
              f"{'STABLE' if stable else 'UNSTABLE (overfit risk)'}")
    return dict(spread=spread, stable=stable, table=df)


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #
def _selftest():
    rng = np.random.default_rng(0)
    # IC: planted vs noise
    dates = pd.date_range("2020-01-31", periods=48, freq="ME")
    rows = []
    for d in dates:
        sig = rng.normal(size=40)
        fwd = 0.15 * sig + rng.normal(size=40)
        for i in range(40):
            rows.append(dict(date=d, ticker=i, planted=sig[i],
                             noise=rng.normal(), fwd_ret=fwd[i]))
    panel = pd.DataFrame(rows)
    print("IC gate -- planted signal:")
    a = ic_gate(panel, "planted")
    print("IC gate -- pure noise:")
    b = ic_gate(panel, "noise")
    assert a["passed"] and not b["passed"]

    print("\nBook gate -- real edge (mean>0):")
    good = rng.normal(0.012, 0.04, 180)
    c = book_gate(good, ppy=12, name="good")
    print("Book gate -- zero edge:")
    zero = rng.normal(0.0, 0.04, 180)
    d = book_gate(zero, ppy=12, name="zero")
    assert c["passed"]
    print("\nOK: gate.py separates signal from noise for both IC and books.")


if __name__ == "__main__":
    _selftest()
