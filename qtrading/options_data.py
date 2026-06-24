from qtrading import config
"""
options_data.py -- source option chains into ONE normalized schema, then cache.

WHERE THE DATA COMES FROM (pick a tier by budget; all reachable from Python):

  Tier 0  yfinance            FREE. Current chains only (no history). Unofficial,
                              rate-limited, can break. Good for: wiring the
                              pipeline + paper-trading the live signal today.
  Tier 1  Alpha Vantage       ~$50/mo. HISTORICAL_OPTIONS returns a full chain
                              (IV + greeks) for ANY past date, 15+ yrs. One HTTP
                              call per (symbol, date). Best cheap path to a real
                              backtest. Free key = 25 req/day (enough to pilot a
                              handful of names).
  Tier 2  ThetaData           ~$40-160/mo. Local Theta Terminal serves a REST API
                              (127.0.0.1:25510). Bulk EOD greeks for a whole
                              expiry in one call -> fast full-universe backtests.
  Tier 3  ORATS / Polygon     ~$200+/mo. Pre-computed greeks, surfaces, 98
                              indicators (ORATS) or tick history (Polygon).
  Tier 4  OptionMetrics IvyDB institutional / academic. The research gold
                              standard; site-licensed, not a casual subscription.

NORMALIZED CHAIN SCHEMA (every adapter returns this; feeds options_signals):
    columns = [expiry(datetime64), dte(int), right('C'/'P'), strike(float),
               iv(float decimal), bid, ask, volume, open_interest]
    plus the call returns a scalar `spot`.

Nothing here requires the rest of the project; it only needs pandas + requests.
"""
from __future__ import annotations

import os
import time
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = config.PROJECT_ROOT / "data" / "options"
CACHE.mkdir(parents=True, exist_ok=True)

SCHEMA = ["expiry", "dte", "right", "strike", "iv", "bid", "ask",
          "volume", "open_interest"]


def _normalize(df: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """Coerce any adapter's frame to SCHEMA, compute dte from asof."""
    df = df.copy()
    df["expiry"] = pd.to_datetime(df["expiry"]).dt.tz_localize(None)
    df["dte"] = (df["expiry"] - pd.Timestamp(asof)).dt.days
    df = df[df["dte"] >= 0]
    for col in ("strike", "iv", "bid", "ask", "volume", "open_interest"):
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["right"] = df["right"].str.upper().str[0]
    return df[SCHEMA].dropna(subset=["strike", "iv"]).reset_index(drop=True)


def _cache_path(source: str, ticker: str, asof: str) -> Path:
    d = CACHE / source / ticker.upper()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{asof}.parquet"


# --------------------------------------------------------------------------- #
# Tier 0 -- yfinance (current chain, free)
# --------------------------------------------------------------------------- #
def from_yfinance(ticker: str) -> tuple[pd.DataFrame, float]:
    """Pull TODAY's full chain via yfinance. Returns (chain, spot)."""
    import yfinance as yf
    t = yf.Ticker(ticker)
    spot = float(t.fast_info["lastPrice"])
    asof = pd.Timestamp.today().normalize()
    frames = []
    for exp in (t.options or []):
        oc = t.option_chain(exp)
        for right, side in (("C", oc.calls), ("P", oc.puts)):
            s = side.rename(columns={
                "impliedVolatility": "iv", "openInterest": "open_interest"})
            s["expiry"] = exp
            s["right"] = right
            frames.append(s[["expiry", "right", "strike", "iv",
                             "bid", "ask", "volume", "open_interest"]])
        time.sleep(0.2)
    chain = _normalize(pd.concat(frames, ignore_index=True), asof) if frames \
        else pd.DataFrame(columns=SCHEMA)
    return chain, spot


# --------------------------------------------------------------------------- #
# Tier 1 -- Alpha Vantage HISTORICAL_OPTIONS (historical, cheap)
# --------------------------------------------------------------------------- #
def from_alphavantage(ticker: str, asof: str,
                      api_key: str | None = None) -> tuple[pd.DataFrame, float]:
    """Full chain for a PAST date. asof='YYYY-MM-DD'. Needs ALPHAVANTAGE_API_KEY.
    Endpoint: function=HISTORICAL_OPTIONS&symbol=..&date=..&require_greeks=true"""
    import requests
    key = api_key or os.environ.get("ALPHAVANTAGE_API_KEY", "demo")
    url = ("https://www.alphavantage.co/query?function=HISTORICAL_OPTIONS"
           f"&symbol={ticker}&date={asof}&require_greeks=true&apikey={key}")
    js = requests.get(url, timeout=30).json()
    data = js.get("data", [])
    if not data:
        return pd.DataFrame(columns=SCHEMA), np.nan
    df = pd.DataFrame(data)
    df = df.rename(columns={
        "expiration": "expiry", "type": "right",
        "implied_volatility": "iv", "open_interest": "open_interest"})
    df["right"] = df["right"].map({"call": "C", "put": "P"}).fillna(df["right"])
    chain = _normalize(df, pd.Timestamp(asof))
    # AV gives no spot; approximate from the most ATM contract's strike
    spot = float(chain.iloc[(chain["strike"] - chain["strike"].median()).abs()
                            .argmin()]["strike"]) if not chain.empty else np.nan
    return chain, spot


# --------------------------------------------------------------------------- #
# Tier 2 -- ThetaData EOD via local Theta Terminal (fast full-universe)
# --------------------------------------------------------------------------- #
def from_thetadata(ticker: str, asof: str,
                   host: str = "http://127.0.0.1:25510") -> tuple[pd.DataFrame, float]:
    """Bulk EOD greeks for all contracts on `asof` (YYYY-MM-DD). Requires a
    running Theta Terminal with an options subscription.
    Docs: http-docs.thetadata.us  /v2/bulk_hist/option/eod"""
    import requests
    ymd = asof.replace("-", "")
    # list expiries, then bulk-EOD each (kept simple; production should batch)
    exps = requests.get(f"{host}/v2/list/expirations",
                        params={"root": ticker}, timeout=30).json().get("response", [])
    frames = []
    for exp in exps:
        r = requests.get(f"{host}/v2/bulk_hist/option/eod",
                         params={"root": ticker, "exp": exp,
                                 "start_date": ymd, "end_date": ymd,
                                 "use_csv": "true", "annotate": "true"}, timeout=60)
        if r.status_code != 200 or not r.text.strip():
            continue
        from io import StringIO
        d = pd.read_csv(StringIO(r.text))
        d = d.rename(columns={"implied_vol": "iv", "right": "right",
                              "strike": "strike", "expiration": "expiry"})
        d["expiry"] = pd.to_datetime(exp, format="%Y%m%d")
        # Theta strikes are in 1/10 cents
        if d["strike"].max() > 10000:
            d["strike"] = d["strike"] / 1000.0
        frames.append(d)
    if not frames:
        return pd.DataFrame(columns=SCHEMA), np.nan
    chain = _normalize(pd.concat(frames, ignore_index=True), pd.Timestamp(asof))
    spot = np.nan  # fetch separately from /v2/hist/stock/eod in production
    return chain, spot


# --------------------------------------------------------------------------- #
# Tier -1 -- Mock source (synthetic, for offline pipeline tests)
# --------------------------------------------------------------------------- #
def from_mock(ticker: str, asof: str, skew: float) -> tuple[pd.DataFrame, float]:
    from qtrading.options_signals import synthetic_chain
    spot = 100.0
    seed = abs(hash((ticker, asof))) % (2**31)
    return synthetic_chain(spot=spot, skew=skew, seed=seed), spot


SOURCES = {
    "yfinance": lambda tk, asof, **k: from_yfinance(tk),
    "alphavantage": from_alphavantage,
    "thetadata": from_thetadata,
    "mock": from_mock,
}


def get_chain(ticker: str, asof: str, source: str = "yfinance",
              use_cache: bool = True, **kw) -> tuple[pd.DataFrame, float]:
    """Unified entry: return (normalized chain, spot), caching to parquet."""
    cp = _cache_path(source, ticker, asof)
    if use_cache and cp.exists():
        df = pd.read_parquet(cp)
        return df, float(df.attrs.get("spot", np.nan))
    chain, spot = SOURCES[source](ticker, asof, **kw)
    if use_cache and not chain.empty:
        chain.attrs["spot"] = spot
        chain.to_parquet(cp)
    return chain, spot


# --------------------------------------------------------------------------- #
# driver: build the long signal panel for the IC harness
# --------------------------------------------------------------------------- #
def build_signal_panel(tickers, dates, source="yfinance",
                       price_loader=None, **kw) -> pd.DataFrame:
    """For each (ticker, date) pull a chain, compute signals, attach forward
    return, and stack into the long panel options_ic.report() expects.

    `price_loader(ticker) -> pd.Series of adjusted closes` supplies spot,
    realized vol, and the forward return. If None, spot from the chain is used
    and fwd_ret/realized are left NaN (signals-only smoke run).
    """
    from qtrading import options_signals as osig
    rows = []
    iv_hist: dict[str, list] = {}
    for asof in dates:
        for tk in tickers:
            chain, spot = get_chain(tk, asof, source=source, **kw)
            if chain.empty:
                continue
            px = price_loader(tk) if price_loader else None
            if px is not None and not px.empty:
                window = px.loc[:asof]
                if len(window) > 21:
                    spot = float(window.iloc[-1])
                    rv = float(window.pct_change().tail(21).std() * np.sqrt(252))
                    fut = px.loc[asof:]
                    fwd = float(fut.iloc[21] / fut.iloc[0] - 1) if len(fut) > 21 else np.nan
                else:
                    rv, fwd = np.nan, np.nan
            else:
                rv, fwd = np.nan, np.nan
            hist = np.array(iv_hist.get(tk, []))
            sig = osig.compute_signals(chain, spot,
                                       atm_iv_history=hist if len(hist) else None,
                                       realized_vol=rv)
            iv_hist.setdefault(tk, []).append(sig.get("atm_iv_30d", np.nan))
            sig.update(date=pd.Timestamp(asof), ticker=tk, fwd_ret=fwd)
            rows.append(sig)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # offline end-to-end demo on the mock source (no network needed)
    from qtrading import options_ic as oic
    tickers = [f"T{i:02d}" for i in range(40)]
    dates = pd.date_range("2022-01-31", periods=36, freq="ME").strftime("%Y-%m-%d")
    # give each name a persistent skew; planted so that high skew -> low fwd ret
    rng = np.random.default_rng(3)
    skew_by_tk = {tk: rng.uniform(0.02, 0.16) for tk in tickers}
    panel = build_signal_panel(tickers, dates, source="mock",
                               skew=0.08)  # placeholder; overwritten below
    # mock can't know fwd_ret, so synthesise an honest demo target tied to iv_skew
    panel["fwd_ret"] = (-8.0 * panel["iv_skew"].fillna(0)
                        + np.random.default_rng(5).normal(scale=0.06, size=len(panel)))
    print("END-TO-END demo (mock source -> signals -> IC):")
    oic.report(panel, ["iv_skew", "vol_spread", "term_slope", "pc_ratio"])
