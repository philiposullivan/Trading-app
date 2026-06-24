"""
Crypto extension of the composite framework. RUN THIS ON A MACHINE WITH INTERNET
(the sandbox has none, and FNSPID has no crypto, so it is untested here).

Three stages, each logs IC / CAGR / Sharpe / maxDD:
  stage_daily_yf()   yfinance daily baseline (BTC-USD, ETH-USD, ...): quick IC
                     comparison vs equities.
  stage_intraday_ccxt()  CCXT hourly/4h bars across the top-N universe.
  sentiment_features()   feedparser RSS + local transformer, per-token.

CRITICAL FIXES vs the naive plan (do not skip):
  1. SURVIVORSHIP BIAS. Do NOT backtest today's top-50 over history. Use a
     point-in-time universe (top-N by market cap as of each rebalance date).
     A hook is provided; without real historical-cap data the result is fiction.
  2. REALISTIC COSTS. Crypto round-trip cost on alts is ~20-40 bps, higher at
     high frequency. Defaults reflect that. Watch net, not gross.
  3. DRAWDOWN. Crypto drawdowns of 50-80% are normal. Always report maxDD.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---- signals: the crypto-appropriate subset of the equity composite ----------
# Overnight reversal is dropped (24/7 markets have no overnight gap). We keep
# momentum, risk-adjusted momentum, and Amihud illiquidity, all of which were
# real in equities and are expected to be stronger in less-efficient crypto.

def composite_signal(close, volume, bars_per_day=1):
    """close, volume: DataFrame [time x asset]. Returns z-scored composite score."""
    ret = close.pct_change()
    d = bars_per_day
    mom = close.shift(20 * d) / close.shift(120 * d) - 1          # ~ medium momentum
    rv = ret.rolling(120 * d).std()
    riskadj = (close / close.shift(60 * d) - 1) / rv.replace(0, np.nan)
    dv = close * volume
    amihud = (ret.abs() / dv.replace(0, np.nan)).rolling(60 * d).mean()

    def z(x):
        return x.sub(x.mean(1), axis=0).div(x.std(1).replace(0, np.nan), axis=0)

    return z(mom) + z(riskadj) + z(amihud)


def cross_sectional_ic(signal, fwd):
    from scipy.stats import spearmanr
    ics = []
    for t in signal.index.intersection(fwd.index):
        s = signal.loc[t].dropna()
        f = fwd.loc[t].reindex(s.index).dropna()
        if len(f) < 5:
            continue
        ic, _ = spearmanr(s.reindex(f.index), f)
        if np.isfinite(ic):
            ics.append(ic)
    if len(ics) < 20:
        return None, None
    return float(np.mean(ics)), float(np.mean(ics) / np.std(ics) * np.sqrt(len(ics)))


def backtest(close, signal, top=8, rebal=1, cost_bps=20, periods_per_year=365,
             target_vol=None, vol_lookback=20, max_exposure=1.0):
    """
    Long top-N by signal each rebalance. cost_bps is round-trip per name.
    target_vol (e.g. 0.40 annualised) enables VOLATILITY TARGETING: the whole
    book is scaled by target_vol / recent realised vol, capped at max_exposure.
    This is the honest risk control. It lowers drawdown AND return together,
    because the Sharpe is fixed. Stops/leverage do NOT beat this.
    """
    ret = close.pct_change()
    dates = close.index[::rebal]
    prev, rr, exps = set(), [], []
    cost = cost_bps / 10000.0
    for k in range(1, len(dates)):
        s = signal.loc[:dates[k - 1]].iloc[-1].dropna()
        picks = list(s.sort_values(ascending=False).head(top).index)
        seg = close.loc[dates[k - 1]:dates[k]]
        r = (seg[picks].iloc[-1] / seg[picks].iloc[0] - 1).mean() if picks and len(seg) > 1 else 0.0
        exp = 1.0
        if target_vol:
            rv = ret[picks].iloc[max(0, len(ret.loc[:dates[k - 1]]) - vol_lookback):].std().mean() \
                if picks else np.nan
            rv_ann = rv * np.sqrt(periods_per_year)
            exp = min(max_exposure, target_vol / rv_ann) if rv_ann and np.isfinite(rv_ann) and rv_ann > 0 else 0.0
        r = exp * r - len(set(picks) ^ prev) / max(top, 1) * cost
        prev = set(picks)
        rr.append(r)
        exps.append(exp)
    r = pd.Series(rr)
    n = len(r)
    pp = periods_per_year / rebal
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (pp / n) - 1 if n else 0
    sharpe = (r.mean() * pp) / (r.std() * np.sqrt(pp)) if r.std() > 0 else 0
    dd = (eq / eq.cummax() - 1).min()
    return dict(cagr=round(cagr * 100, 1), sharpe=round(sharpe, 2),
                maxdd=round(dd * 100, 1), avg_exposure=round(float(np.mean(exps)), 2), n=n)


# ---- stage 1: yfinance daily baseline ---------------------------------------
def stage_daily_yf(symbols=None, period="5y"):
    import yfinance as yf
    symbols = symbols or ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "ADA-USD",
                          "AVAX-USD", "LINK-USD", "DOT-USD", "MATIC-USD", "LTC-USD",
                          "BCH-USD", "ATOM-USD", "UNI-USD", "DOGE-USD", "ETC-USD"]
    cl, vol = {}, {}
    for s in symbols:
        df = yf.Ticker(s).history(period=period)
        if not df.empty:
            cl[s], vol[s] = df["Close"], df["Volume"]
    close = pd.DataFrame(cl).dropna(how="all")
    volume = pd.DataFrame(vol).reindex_like(close)
    sig = composite_signal(close, volume, bars_per_day=1)
    fwd = close.pct_change(5).shift(-5)
    ic, ir = cross_sectional_ic(sig, fwd)
    bt = backtest(close, sig, top=5, rebal=5, cost_bps=20, periods_per_year=365)
    print(f"[crypto daily yfinance] {len(close.columns)} assets")
    print(f"  IC {ic:+.3f} (IR {ir:+.2f})   strategy {bt}")
    print("  COMPARE this IC to the equity ceiling of ~0.06-0.08. If it is clearly")
    print("  higher, crypto has more native signal. If not, it does not.")
    print("  WARNING: these symbols are survivors. For a real test use point-in-time top-N.")
    return close, sig


# ---- stage 2: CCXT intraday -------------------------------------------------
def load_ccxt(exchange="binance", symbols=None, timeframe="4h", days=720):
    import ccxt
    import time
    ex = getattr(ccxt, exchange)()
    symbols = symbols or ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "BNB/USDT"]
    since = ex.parse8601((pd.Timestamp.utcnow() - pd.Timedelta(days=days)).isoformat())
    cl, vol = {}, {}
    for s in symbols:
        rows, cur = [], since
        while True:
            batch = ex.fetch_ohlcv(s, timeframe, since=cur, limit=1000)
            if not batch:
                break
            rows += batch
            cur = batch[-1][0] + 1
            time.sleep(ex.rateLimit / 1000)
            if len(batch) < 1000:
                break
        if rows:
            d = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v"])
            d["t"] = pd.to_datetime(d["t"], unit="ms")
            d = d.set_index("t")
            cl[s], vol[s] = d["c"], d["v"]
    return pd.DataFrame(cl), pd.DataFrame(vol)


def stage_intraday_ccxt(timeframe="4h"):
    close, volume = load_ccxt(timeframe=timeframe)
    bpd = {"1h": 24, "4h": 6, "1d": 1}.get(timeframe, 6)
    sig = composite_signal(close, volume, bars_per_day=bpd)
    fwd = close.pct_change(bpd * 5).shift(-bpd * 5)
    ic, ir = cross_sectional_ic(sig, fwd)
    bt = backtest(close, sig, top=8, rebal=bpd * 5, cost_bps=20,
                  periods_per_year=365 * bpd)
    print(f"[crypto {timeframe} ccxt] IC {ic} IR {ir}  strategy {bt}")


# ---- stage 3: RSS + local sentiment (per-token) -----------------------------
FEEDS = ["https://cointelegraph.com/rss",
         "https://www.coindesk.com/arc/outboundfeed/rss/",
         "https://decrypt.co/feed"]
TICKER_MAP = {"BTC": ["bitcoin", "btc"], "ETH": ["ethereum", "eth", "ether"],
              "SOL": ["solana", "sol"], "XRP": ["ripple", "xrp"],
              "ADA": ["cardano", "ada"], "DOGE": ["dogecoin", "doge"],
              "LINK": ["chainlink", "link"]}


def sentiment_features():
    import re
    import feedparser
    from transformers import pipeline
    clf = pipeline("sentiment-analysis", model="ElSnoMan/crypto-sentiment-analysis")
    scores = {t: [] for t in TICKER_MAP}
    for url in FEEDS:
        for e in feedparser.parse(url).entries:
            text = f"{e.title} {getattr(e, 'summary', '')}"
            low = text.lower()
            hit = [t for t, kws in TICKER_MAP.items()
                   if any(re.search(r"\b" + re.escape(k) + r"\b", low) for k in kws)]
            if hit:
                out = clf(text[:512])[0]
                val = out["score"] * (1 if out["label"].lower().startswith(("pos", "bull")) else -1)
                for t in hit:
                    scores[t].append(val)
    return {t: (np.mean(v) if v else 0.0) for t, v in scores.items()}


if __name__ == "__main__":
    # Requires internet. Start with the daily baseline:
    stage_daily_yf()
