"""
Macro features from FRED — point-in-time, causally aligned.

Per NEXT_STEPS research (Quantitative Infrastructure Expansion): macroeconomic
features must use the RELEASE date, not the observation (period-end) date, to
avoid look-ahead bias. FRED does NOT expose release dates via the public
FredReader; we use known conservative publication lags:

  - DFF (Fed funds effective, daily)        -> same business day (released next morning)
  - CPIAUCSL (CPI All Items, monthly)       -> observation + 15 calendar days
  - A191RL1Q225SBEA (Real GDP % q/q)        -> observation + 30 calendar days
  - GDPC1 (Real GDP level, quarterly)       -> observation + 30 calendar days
  - GFDEGDQ188S (Public debt % GDP, q)      -> observation + 60 calendar days (conservative)

All series are re-indexed to daily frequency, point-in-time shifted by the
release lag, then forward-filled causally. Linear interpolation is prohibited
(per the research). Step-function propagation only.

Cache: data/macro/<series_id>.csv (with observation_date, release_date, value).
"""
from __future__ import annotations
import os
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

import datetime as dt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np

CACHE = Path("data/macro")
CACHE.mkdir(parents=True, exist_ok=True)

# Conservative FRED release lags (calendar days) for each series.
# Source: FRED publishes most monthly series mid-month following the observation
# month, quarterly series ~30 days after quarter-end. Debt-related quarterly
# series are slower (~60d). DFF is daily and effectively same-day (released
# overnight by the NY Fed).
RELEASE_LAG_DAYS = {
    "DFF":            1,     # Fed Funds Effective Rate (daily)
    "DFEDTARU":       1,     # Fed Funds Target Upper (daily)
    "DFEDTARL":       1,     # Fed Funds Target Lower (daily)
    "CPIAUCSL":       15,    # CPI All Items (monthly)
    "A191RL1Q225SBEA":30,    # Real GDP % q/q (quarterly)
    "GDPC1":          30,    # Real GDP (quarterly)
    "GFDEGDQ188S":    60,    # Public Debt / GDP (quarterly)
    "DGS10":          1,     # 10y Treasury yield (daily)
    "DGS2":           1,     # 2y Treasury yield (daily)
    "T10Y2Y":          1,     # 10y-2y spread (daily) -- constructed
}

START, END = "2006-01-01", "2024-12-31"  # extend beyond FNSPID for OOS


def _fetch_series_fred(series_id: str, start=START, end=END) -> pd.DataFrame:
    """Fetch a FRED series via the public FRED API (no auth needed for the JSON
    endpoint), return DataFrame indexed by observation_date with columns
    ['value']. Caches to data/macro/<id>.csv.

    We bypass pandas_datareader because the package depends on `distutils`
    which was removed in Python 3.12+. The plain JSON endpoint at
    https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES> works without
    any API key for all series used here, returning a CSV with observation_date
    and the series value.
    """
    cache = CACHE / f"{series_id}.csv"
    # Cache valid for 7 days; FRED revisions are infrequent
    if cache.exists():
        try:
            cached = pd.read_csv(cache, parse_dates=["observation_date"])
            if not cached.empty:
                last_obs = cached["observation_date"].max()
                # Refresh if cache is older than 14 days relative to end
                if last_obs >= pd.Timestamp(end) - pd.Timedelta(days=14):
                    return cached.set_index("observation_date")
        except Exception:
            pass

    try:
        import requests
    except ImportError:
        raise RuntimeError("requests not installed")

    url = (f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
           f"&cosd={start}&coed={end}")
    print(f"[macro] fetching {series_id} from FRED...")
    try:
        r = requests.get(url, timeout=30,
                         headers={"User-Agent": "QuantPipeline/1.0"})
        if r.status_code != 200:
            print(f"  ! HTTP {r.status_code} for {series_id}")
            return pd.DataFrame()
        # Parse CSV body. First line is header: observation_date,SERIES_ID
        from io import StringIO
        df = pd.read_csv(StringIO(r.text))
        if df.empty or len(df.columns) < 2:
            print(f"  ! empty response body for {series_id}")
            return pd.DataFrame()
        # First column is 'observation_date', second is the value
        df = df.rename(columns={df.columns[0]: "observation_date",
                                df.columns[1]: "value"})
        df["observation_date"] = pd.to_datetime(df["observation_date"],
                                                errors="coerce")
        df = df.dropna(subset=["observation_date"])
        # Coerce value column to numeric (FRED uses '.' for missing in some series)
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["value"])
        df = df.set_index("observation_date").sort_index()
    except Exception as e:
        print(f"  ! fetch failed for {series_id}: {e}")
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    # Cache the raw observation-date series (we'll shift on read)
    df.to_csv(cache)
    return df


def _pit_resample_daily(series_obs: pd.Series, release_lag_days: int,
                        daily_index: pd.DatetimeIndex) -> pd.Series:
    """Given a series indexed by OBSERVATION date, return it re-indexed to a
    daily index where each row's value is the most-recent observation that was
    PUBLICLY AVAILABLE on that day.

    Public availability = observation_date + release_lag_days.

    Step-function forward-fill ONLY. No linear interpolation. This is the
    causal rule per the research.
    """
    release_dates = series_obs.index + pd.Timedelta(days=release_lag_days)
    released = pd.Series(series_obs.values, index=release_dates)
    # Reindex to daily: at each business day, take the LAST released obs <= today
    # that we know about, then ffill.
    return released.reindex(daily_index).ffill()


def load_macro_daily(feature_set="core", daily_index=None):
    """Return a DataFrame of daily macro features, causally forward-filled,
    indexed by daily business dates.

    feature_set options:
      - "core":     DFF, CPIAUCSL_yoy, DGS10, DGS2, T10Y2Y (5 features)
      - "extended": core + GDPC1_qoq (real GDP % change), GFDEGDQ188S (debt/GDP)
      - "all":      all series in RELEASE_LAG_DAYS

    daily_index: optional business-day datetime index to reindex to. If None,
    uses union of all series' release dates between START and END.
    """
    series_to_load = {
        "core":     ["DFF", "CPIAUCSL", "DGS10", "DGS2", "T10Y2Y"],
        "extended": ["DFF", "CPIAUCSL", "DGS10", "DGS2", "T10Y2Y",
                     "GDPC1", "GFDEGDQ188S", "A191RL1Q225SBEA"],
        "all":      list(RELEASE_LAG_DAYS.keys()),
    }[feature_set]

    if daily_index is None:
        # Default to business days across FNSPID-era+ window
        daily_index = pd.bdate_range(START, END, name="Date")

    out = pd.DataFrame(index=daily_index)
    for sid in series_to_load:
        lag = RELEASE_LAG_DAYS.get(sid, 30)  # conservative default
        df = _fetch_series_fred(sid)
        if df.empty:
            continue

        # Compute derived features
        if sid == "CPIAUCSL":
            # Use YoY % change rather than index level (avoids huge magnitudes)
            yoy = df["value"].pct_change(12) * 100  # monthly -> 12 = YoY
            out[f"{sid}_yoy"] = _pit_resample_daily(yoy, lag, daily_index)
        elif sid in ("GDPC1",):
            # Real GDP: % change from prior quarter
            qoq = df["value"].pct_change() * 100
            out[f"{sid}_qoq"] = _pit_resample_daily(qoq, lag, daily_index)
        elif sid == "A191RL1Q225SBEA":
            # Already a % change series
            out[f"{sid}_qoq"] = _pit_resample_daily(df["value"], lag, daily_index)
        else:
            # Yield/spread/rate series — use level directly
            out[sid] = _pit_resample_daily(df["value"], lag, daily_index)

    # Reasonable sanity-clip on yields/spreads (no extreme outliers)
    for col in out.columns:
        med = out[col].median()
        spread = (out[col] - med).abs()
        mask = spread > 50  # e.g. yield of 100% is almost certainly an error
        if mask.any():
            out.loc[mask, col] = med  # collapse to median (don't propagate clearly-bad)

    return out


if __name__ == "__main__":
    df = load_macro_daily("extended")
    print("\nMacro features loaded:")
    print(f"  shape={df.shape}, date range {df.index.min().date()}"
          f" .. {df.index.max().date()}")
    print(f"  columns: {list(df.columns)}")
    print("\nLast 5 rows:")
    print(df.tail(5).round(3))
    print("\nNon-null counts:")
    print(df.notna().sum())
