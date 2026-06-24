"""
barbell_experiment.py -- evaluate the 'make more money' levers concretely on a
common window (2023-2026, where crypto data exists):

  CORE      = proven equity-momentum + VRP combine (low vol, ~Sharpe 1.4)
  SLEEVE    = crypto TSMOM (high return density, high vol, low equity corr)
  BARBELL   = w_core*CORE + w_sleeve*SLEEVE at several mixes
  LEVERAGE  = CORE scaled 2x/3x (the financing-drag path, for comparison)
  reference = 100% sleeve, BTC buy&hold

Reports CAGR, vol, maxDD, Sharpe, and growth of EUR10k. HONEST caveat: 2023-2026
is a short, crypto-favourable, equity-bull window AND the equity book here is
survivorship-tilted, so absolute numbers are optimistic -- read the RELATIVE
risk/return tradeoff, not the levels.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from qtrading import deploy_sizer as ds, crypto_trend as ct, gate

FIN = 0.05


def monthly_core():
    b = ds.books()
    c = ds.inv_vol(b[["equity", "vrp"]])
    c.index = pd.to_datetime(c.index)
    return c


def monthly_crypto():
    px = pd.read_csv("data/crypto/trend_prices.csv", index_col=0, parse_dates=True)
    net = ct.tsmom_backtest(px, lookback=60, longshort=True, verbose=False)  # daily
    m = (1 + net).resample("ME").prod() - 1
    btc = px["BTC/USDT"].resample("ME").last().pct_change()
    return m, btc


def stats(r, ppy=12):
    r = r.dropna().to_numpy()
    eq = np.cumprod(1 + r)
    return dict(cagr=gate.cagr(r, ppy) * 100, vol=r.std() * np.sqrt(ppy) * 100,
                sharpe=gate.sharpe(r, ppy), maxdd=gate.maxdd(r) * 100,
                grow=10000 * eq[-1])


def lever(r, L):
    return L * r - (L - 1) * FIN / 12


def main():
    core = monthly_core()
    cry, btc = monthly_crypto()
    df = pd.concat([core.rename("core"), cry.rename("crypto"), btc.rename("btc")],
                   axis=1).dropna()
    df = df[df.index >= "2023-01-01"]
    print("=" * 78)
    print(f"BARBELL EXPERIMENT  (common window {df.index[0].date()}..{df.index[-1].date()}, "
          f"{len(df)} months)")
    print("=" * 78)
    print(f"  core-crypto correlation: {df['core'].corr(df['crypto']):+.2f}\n")
    rows = {
        "100% CORE (proven)":        df["core"],
        "CORE 2x leverage":          lever(df["core"], 2),
        "CORE 3x leverage":          lever(df["core"], 3),
        "BARBELL 90/10 core/crypto": 0.90 * df["core"] + 0.10 * df["crypto"],
        "BARBELL 80/20":             0.80 * df["core"] + 0.20 * df["crypto"],
        "BARBELL 70/30":             0.70 * df["core"] + 0.30 * df["crypto"],
        "100% CRYPTO TSMOM":         df["crypto"],
        "BTC buy & hold":            df["btc"],
    }
    print(f"  {'approach':<28}{'CAGR%':>8}{'vol%':>7}{'Sharpe':>8}{'maxDD%':>8}{'EUR10k->':>11}")
    for name, r in rows.items():
        s = stats(r)
        print(f"  {name:<28}{s['cagr']:>+8.1f}{s['vol']:>7.0f}{s['sharpe']:>8.2f}"
              f"{s['maxdd']:>+8.1f}{s['grow']:>11,.0f}")
    print("\n  Read: the barbell adds crypto's return density at a small weight while")
    print("  the low-correlation muting drawdown vs going all-in. Leverage on the")
    print("  low-vol core lags the barbell (vol drag). HONEST: short crypto-bull")
    print("  window + survivorship in core => levels optimistic; compare the SHAPES.")


if __name__ == "__main__":
    main()
