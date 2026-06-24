"""
Zero-cost data ingestion: prices, candlestick charts, and news headlines.

- Prices come from yfinance (free, no key).
- Charts are rendered with mplfinance and saved as PNG.
- News headlines come from yfinance's built-in news feed (no key).

Every function degrades gracefully: if the network or yfinance is unavailable,
synthetic random-walk data is generated so the pipeline still runs end to end
(used by `python main.py demo` and by the offline test path).
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

from qtrading import config

warnings.filterwarnings("ignore")

try:
    import yfinance as yf
except Exception:  # pragma: no cover - yfinance always expected, guard anyway
    yf = None

try:
    import mplfinance as mpf
except Exception:
    mpf = None


# --- Synthetic fallback ------------------------------------------------------
def _period_to_days(period):
    p = str(period).lower()
    if p == "max":
        return 750
    try:
        if p.endswith("mo"):
            return int(float(p[:-2]) * 21)
        if p.endswith("y"):
            return int(float(p[:-1]) * 252)
        if p.endswith("d"):
            return int(p[:-1])
    except ValueError:
        pass
    return 250


def _synth_n(period, interval):
    if interval == "1d":
        return max(_period_to_days(period), 80)
    return {"5m": 78, "15m": 60, "1h": 120}.get(interval, 250)


def synthetic_ohlc(n=180, freq="D", start_price=100.0, seed=None):
    """Generate a believable random-walk OHLCV frame for offline use."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=pd.Timestamp.utcnow().normalize(), periods=n, freq=freq)
    # Daily log returns with mild drift and occasional shocks.
    rets = rng.normal(0.0005, 0.02, n)
    shocks = rng.choice([0, 1], size=n, p=[0.96, 0.04]) * rng.normal(0, 0.08, n)
    rets = rets + shocks
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[start_price], close[:-1]])
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.01, n)))
    vol = rng.integers(1_000_000, 50_000_000, n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


# --- Prices ------------------------------------------------------------------
def get_history(ticker, period="2y", interval="1d", allow_synthetic=True,
                force_synthetic=False):
    """Return an OHLCV DataFrame (capitalised columns, DatetimeIndex)."""
    if force_synthetic:
        n = _synth_n(period, interval)
        return synthetic_ohlc(n=n, seed=abs(hash((ticker, interval))) % (2**32))

    # Prefer local FNSPID daily prices when enabled and available (offline).
    if interval == "1d" and config.PRICE_SOURCE in ("auto", "fnspid"):
        try:
            from qtrading import fnspid
            if fnspid.has_prices(ticker):
                fdf = fnspid.load_prices(ticker)
                if not fdf.empty:
                    if period != "max":
                        k = _period_to_days(period)
                        if k < len(fdf):
                            fdf = fdf.tail(k)
                    return fdf
        except Exception:
            pass

    if yf is None:
        if allow_synthetic:
            n = _synth_n(period, interval)
            return synthetic_ohlc(n=n, seed=abs(hash((ticker, interval))) % (2**32))
        return pd.DataFrame()

    try:
        df = yf.Ticker(ticker).history(period=period, interval=interval,
                                       auto_adjust=False)
    except Exception:
        df = pd.DataFrame()

    if df is None or df.empty:
        if allow_synthetic:
            n = _synth_n(period, interval)
            return synthetic_ohlc(n=n, seed=abs(hash((ticker, interval))) % (2**32))
        return pd.DataFrame()

    # Keep only the standard columns we use.
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    return df[keep].dropna()


def get_latest_price(ticker, force_synthetic=False):
    df = get_history(ticker, period="5d", interval="1d",
                     force_synthetic=force_synthetic)
    if df.empty:
        return None
    return float(df["Close"].iloc[-1])


# --- Charts ------------------------------------------------------------------
def generate_charts(ticker, force_synthetic=False):
    """Render the configured timeframe charts. Returns {label: png_path}."""
    paths = {}
    if mpf is None:
        return paths

    safe = ticker.replace("/", "_").replace("-", "_")
    for label, period, interval, tail in config.CHART_TIMEFRAMES:
        df = get_history(ticker, period=period, interval=interval,
                         force_synthetic=force_synthetic)
        if df.empty or len(df) < 3:
            continue
        if tail and len(df) > tail:
            df = df.tail(tail)

        out = config.CHART_DIR / f"{safe}_{label}.png"
        mavs = tuple(m for m in config.CHART_MAVS if m < len(df)) or None
        try:
            kwargs = dict(
                type="candle",
                style="yahoo",
                volume=config.CHART_SHOW_VOLUME and "Volume" in df.columns,
                title=f"{ticker}  ({label.replace('_', ' ')})",
                figratio=(16, 9),
                figscale=1.0,
                savefig=dict(fname=str(out), dpi=110, pad_inches=0.25,
                             bbox_inches="tight"),
            )
            if mavs:
                kwargs["mav"] = mavs
            mpf.plot(df, **kwargs)
            paths[label] = str(out)
        except Exception:
            continue
    return paths


# --- News --------------------------------------------------------------------
def _extract_headline(item):
    """yfinance news item shape changed over versions; handle both."""
    if not isinstance(item, dict):
        return None, None
    title = item.get("title")
    summary = item.get("summary") or item.get("publisher")
    content = item.get("content")
    if isinstance(content, dict):
        title = title or content.get("title")
        summary = summary or content.get("summary") or content.get("description")
    return title, summary


def get_news(ticker, limit=None, force_synthetic=False):
    """Return a list of {'title','summary'} dicts of recent headlines."""
    limit = limit or config.NEWS_LIMIT
    if force_synthetic or yf is None:
        return _synthetic_news(ticker, limit)

    items = []
    try:
        raw = yf.Ticker(ticker).news or []
    except Exception:
        raw = []

    for it in raw[:limit]:
        title, summary = _extract_headline(it)
        if title:
            items.append({"title": title, "summary": summary or ""})

    if not items:
        return _synthetic_news(ticker, limit)
    return items


def _synthetic_news(ticker, limit):
    samples = [
        f"{ticker} surges to record high as demand shatters expectations",
        f"Analysts raise {ticker} target after strong, confident guidance",
        f"{ticker} rally continues on upbeat earnings beat",
        f"Concerns grow over {ticker} as volatility spikes",
        f"{ticker} slumps amid unclear outlook and weak sentiment",
        f"{ticker} faces uncertainty after surprise CEO change",
        f"Mixed signals for {ticker} as market weighs risks",
        f"{ticker} holds steady ahead of key economic data",
    ]
    rng = np.random.default_rng(abs(hash(ticker)) % (2**32))
    chosen = rng.choice(samples, size=min(limit, len(samples)), replace=False)
    return [{"title": t, "summary": ""} for t in chosen]


def news_to_text(news_items):
    lines = []
    for i, it in enumerate(news_items, 1):
        line = f"{i}. {it['title']}"
        if it.get("summary"):
            line += f" - {it['summary']}"
        lines.append(line)
    return "\n".join(lines)


def news_dataframe(tickers=None, force_synthetic=False):
    """Current yfinance headlines as a normalised headline/date/stock frame.

    Dates are 'today', so these rows seed forward collection: they only become
    labelled training rows once HORIZON_DAYS of future prices exist.
    """
    tickers = tickers or list(config.WATCHLIST.keys())
    today = pd.Timestamp.today().normalize().date()
    rows = []
    for t in tickers:
        for it in get_news(t, force_synthetic=force_synthetic):
            rows.append({"headline": it["title"], "date": today, "stock": t.upper()})
    return pd.DataFrame(rows, columns=["headline", "date", "stock"])
