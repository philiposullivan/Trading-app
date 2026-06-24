"""
Alpha Vantage NEWS_SENTIMENT source.

Pulls historical news for a date range (free tier: 25 requests/day, 5/min, up to
~1000 articles per call) and returns a frame normalised to headline/date/stock so
it can flow straight into the historical_news aligner. It also carries Alpha
Vantage's own sentiment score through as the av_sentiment column.

Crypto tickers are mapped to Alpha Vantage's CRYPTO:BTC style for the query but
kept as BTC-USD in the output so they align with yfinance price history.
"""

from __future__ import annotations

import time
import json
import datetime as dt

import pandas as pd

from qtrading import config

try:
    import requests
except Exception:
    requests = None

AV_URL = "https://www.alphavantage.co/query"


# --- Daily call accounting (separate from Gemini) ----------------------------
def _load_usage():
    try:
        return json.loads(config.AV_USAGE_FILE.read_text())
    except Exception:
        return {}


def _today():
    return dt.date.today().isoformat()


def calls_made_today():
    u = _load_usage()
    return u.get("count", 0) if u.get("date") == _today() else 0


def _record_call():
    u = _load_usage()
    if u.get("date") != _today():
        u = {"date": _today(), "count": 0}
    u["count"] = u.get("count", 0) + 1
    try:
        config.AV_USAGE_FILE.write_text(json.dumps(u))
    except Exception:
        pass


def can_call():
    return calls_made_today() < config.AV_DAILY_CALL_CAP


# --- Symbols / formatting ----------------------------------------------------
def av_symbol(ticker):
    t = ticker.upper()
    if t.endswith("-USD"):
        return "CRYPTO:" + t[:-4]
    return t


def _fmt(d):
    return d.strftime("%Y%m%dT%H%M")


# --- Fetch -------------------------------------------------------------------
def fetch_ticker(ticker, lookback_days=None, limit=None, throttle=True,
                 verbose=False):
    if requests is None or not config.has_alphavantage() or not can_call():
        return pd.DataFrame()

    lookback_days = lookback_days or config.AV_LOOKBACK_DAYS
    limit = limit or config.AV_ARTICLES_PER_CALL
    now = dt.datetime.utcnow()
    t_from = now - dt.timedelta(days=lookback_days)
    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": av_symbol(ticker),
        "time_from": _fmt(t_from),
        "time_to": _fmt(now),
        "limit": limit,
        "sort": "EARLIEST",
        "apikey": config.ALPHAVANTAGE_API_KEY,
    }
    try:
        resp = requests.get(AV_URL, params=params, timeout=30)
        data = resp.json()
    except Exception as e:
        if verbose:
            print(f"  Alpha Vantage error for {ticker}: {type(e).__name__}")
        return pd.DataFrame()

    _record_call()

    if "feed" not in data:
        if verbose:
            msg = (data.get("Information") or data.get("Note")
                   or data.get("Error Message") or str(data)[:160])
            print(f"  Alpha Vantage: no feed for {ticker} ({msg[:120]})")
        return pd.DataFrame()

    sym = av_symbol(ticker)
    rows = []
    for it in data["feed"]:
        title = it.get("title")
        tp = it.get("time_published", "")
        if not title or not tp:
            continue
        try:
            when = dt.datetime.strptime(tp, "%Y%m%dT%H%M%S")
        except ValueError:
            continue
        score = it.get("overall_sentiment_score")
        for ts in it.get("ticker_sentiment", []):
            if ts.get("ticker") == sym:
                try:
                    score = float(ts.get("ticker_sentiment_score"))
                except (TypeError, ValueError):
                    pass
                break
        rows.append({"headline": title, "date": when,
                     "stock": ticker.upper(), "av_sentiment": score})

    if throttle and can_call():
        time.sleep(13)  # keep under 5 requests/minute
    return pd.DataFrame(rows)


def fetch_watchlist(tickers=None, verbose=True):
    tickers = tickers or list(config.WATCHLIST.keys())
    frames = []
    for t in tickers:
        if not can_call():
            if verbose:
                print(f"  reached Alpha Vantage daily cap "
                      f"({config.AV_DAILY_CALL_CAP}); stopping")
            break
        df = fetch_ticker(t, verbose=verbose)
        if verbose:
            print(f"  {t:9s} {len(df):4d} articles")
        if not df.empty:
            frames.append(df)
    cols = ["headline", "date", "stock", "av_sentiment"]
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)
