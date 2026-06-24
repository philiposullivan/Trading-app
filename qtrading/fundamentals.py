"""
SEC EDGAR fundamentals features (point-in-time by filing date).

Per NEXT_STEPS research: SEC EDGAR is a free, no-auth public utility.
edgartools retrieves XBRL-tagged filings back to ~1994. The release_timestamp
(FILING date) is the POINT-IN-TIME marker — by joining features to the
filed-date (not quarter-end date), we eliminate announcement-lag bias.

Metrics: revenue, operating_income, net_income, total_assets,
total_liabilities, stockholders_equity, current_assets, current_liabilities,
capital_expenditures, shares_outstanding_diluted, current_ratio, debt_to_assets
-> derived: net_margin, debt_to_equity, roe, qoq_rev_growth

Cache: data/fundamentals/<ticker>.json (one record per fiscal period).
Each record: {"filing_date": str, "fiscal_period": str,
              "report_date": str,  # trailing period end
              ...metrics...}
"""
from __future__ import annotations
import os
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

import json
import warnings
warnings.filterwarnings('ignore')

import time
from pathlib import Path
import pandas as pd
import numpy as np

CACHE = Path("data/fundamentals")
CACHE.mkdir(parents=True, exist_ok=True)

EDGAR_IDENTITY = "research.analyst@firm.com"

# Key metrics we extract per filing. These come from get_financial_metrics()
# but None values are common (especially OCF/FCF); we coerce to NaN.
KEY_METRICS = [
    "revenue", "operating_income", "net_income", "total_assets",
    "total_liabilities", "stockholders_equity", "current_assets",
    "current_liabilities", "capital_expenditures", "shares_outstanding_diluted",
    "current_ratio", "debt_to_assets",
]


def _set_identity():
    from edgar import set_identity
    set_identity(EDGAR_IDENTITY)


def _company(ticker):
    from edgar import Company
    return Company(ticker.upper())


def _get_both_financials(c):
    """Try both annual and quarterly financials. Returns (annual_metrics_list,
    quarterly_metrics_list) where each item has filing_date field."""
    out = {"annual": [], "quarterly": []}

    try:
        af = c.get_financials()
        am = _metrics_dict_with_filing(af)
        if am:
            out["annual"].append(am)
    except Exception as e:
        print(f"  ! annual error: {e}")

    try:
        qf = c.get_quarterly_financials()
        qm = _metrics_dict_with_filing(qf)
        if qm:
            out["quarterly"].append(qm)
    except Exception as e:
        # Quarterly financials error is common for newly-listed names
        pass

    return out


def _metrics_dict_with_filing(financials_obj):
    """get_financial_metrics() returns a dict for the most recent period of
    that financials object. We augmente it with the filing_date from the
    financials' XBRL report."""
    d = financials_obj.get_financial_metrics()
    if not d:
        return None
    # The Financials object wraps a filing; its .filing_date may be present
    fdate = getattr(financials_obj, "filing_date", None)
    if fdate is None:
        # Try via report
        try:
            fdate = financials_obj.report.filing_date
        except Exception:
            fdate = None
    period = getattr(financials_obj, "fiscal_period", None)
    if period is None:
        try:
            period = financials_obj.report.period
        except Exception:
            period = None
    d["_filing_date"] = str(fdate) if fdate else None
    d["_fiscal_period"] = str(period) if period else None
    return d


def _historical_filings(c, form):
    """For 10-K and 10-Q filings, retrieve their list with filing dates."""
    try:
        filings = c.get_filings(form=form)
        return filings
    except Exception as e:
        print(f"  ! get_filings({form}) error: {e}")
        return None


def _iter_historical_metrics(c, form, max_filings=40):
    """Iterate over historical 10-K (annual) or 10-Q (quarterly) filings,
    calling get_financial_metrics() on each to build a time series.

    `max_filings` caps how many we process (newest first) to bound runtime —
    some companies have 100+ filings and parsing each XBRL takes seconds.
    """
    out = []
    try:
        filings = c.get_filings(form=form)
    except Exception as e:
        print(f"  ! get_filings({form}) error: {e}")
        return out

    # filings is an EntityFilings collection; iterate
    try:
        items = list(filings)
    except TypeError:
        items = []
    if not items:
        # Try the .latest() syntax  -- fallback
        try:
            latest = filings.latest()
            items = [latest]
        except Exception:
            items = []

    # Newest first: sort by filing_date descending so we cap to most recent
    try:
        items = sorted(items, key=lambda f: getattr(f, "filing_date", "") or "",
                       reverse=True)
    except Exception:
        pass

    items = items[:max_filings]
    print(f"  {form}: processing {len(items)} filings (capped at {max_filings})")
    for i, fl in enumerate(items):
        try:
            # The .obj() returns a TenQ/TenK which has a `.financials` attribute
            obj = fl.obj()
            fins = getattr(obj, "financials", None)
            if fins is None:
                continue
            # fins is a Financials that has get_financial_metrics()
            if hasattr(fins, "get_financial_metrics"):
                d = fins.get_financial_metrics()
                if d:
                    fdate = getattr(fl, "filing_date", None) or getattr(obj, "filing_date", None)
                    period = getattr(fl, "period_of_report", None) or getattr(obj, "period_of_report", None)
                    d["_filing_date"] = str(fdate) if fdate else None
                    d["_fiscal_period"] = str(period) if period else None
                    out.append(d)
        except Exception as e:
            if i < 3:
                print(f"    item {i}: {e}")
            continue
    return out


def _to_df(records, ticker):
    """Normalize a list of get_financial_metrics dicts to a clean DataFrame
    indexed by filing_date, with derived features."""
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records).sort_values("_filing_date")
    df = df.drop_duplicates(subset=["_filing_date"], keep="last")

    # Coerce metric columns to numeric
    for col in KEY_METRICS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["filing_date"] = pd.to_datetime(df["_filing_date"], errors="coerce")
    df = df.dropna(subset=["filing_date"]).set_index("filing_date")

    # Derived ratios
    if "net_income" in df.columns and "revenue" in df.columns:
        df["net_margin"] = df["net_income"].div(df["revenue"].replace(0, np.nan))
    if "net_income" in df.columns and "stockholders_equity" in df.columns:
        df["roe"] = df["net_income"].div(df["stockholders_equity"].replace(0, np.nan))
    if "total_liabilities" in df.columns and "stockholders_equity" in df.columns:
        df["debt_to_equity"] = df["total_liabilities"].div(
            df["stockholders_equity"].replace(0, np.nan))
    if "operating_income" in df.columns and "total_assets" in df.columns:
        df["roa_operating"] = df["operating_income"].div(
            df["total_assets"].replace(0, np.nan))
    # QoQ revenue growth (within ticker series, assuming quarterly cadence)
    if "revenue" in df.columns:
        df["rev_qoq"] = df["revenue"].pct_change()
        df["rev_yoy"] = df["revenue"].pct_change(4)  # approx annual lag for quarterly

    # Drop helper columns we don't need as features
    keep_cols = [c for c in df.columns if c not in ("_fiscal_period",)]
    df = df[keep_cols]

    df.attrs["ticker"] = ticker
    return df


def load_fundamentals(ticker: str, refresh=False) -> pd.DataFrame:
    """Return a DataFrame of historical fundamentals (quarterly preferred, with
    annual fallback) indexed by FILING DATE for the given ticker.

    Cache is a JSON list of metric dicts; refresh=True re-pulls everything.
    """
    ticker = ticker.upper()
    cache = CACHE / f"{ticker}.json"
    if cache.exists() and not refresh:
        try:
            df = pd.read_json(cache, orient="records")
            if not df.empty:
                # read_json of list-of-dicts; set index if _filing_date present
                if "_filing_date" in df.columns:
                    df["_filing_date"] = pd.to_datetime(df["_filing_date"], errors="coerce")
                    df = df.dropna(subset=["_filing_date"]).set_index("_filing_date")
                    df = df.sort_index()
                return _to_df(df.reset_index().to_dict("records"), ticker)
        except Exception as e:
            print(f"  ! cache read failed for {ticker}: {e}")

    print(f"[edgar] loading historical filings for {ticker}...")
    try:
        _set_identity()
        c = _company(ticker)
    except Exception as e:
        print(f"  ! Company({ticker}) error: {e}")
        return pd.DataFrame()

    # Try quarterly (10-Q) first — higher resolution
    qrecords = _iter_historical_metrics(c, "10-Q")
    # Then annual (10-K) if quarterly series has gaps in old years
    arecords = _iter_historical_metrics(c, "10-K")
    records = qrecords + arecords
    if not records:
        print(f"  ! no recordable filings for {ticker}")
        return pd.DataFrame()

    # Cache raw records as JSON list-of-dicts
    try:
        with open(cache, "w") as f:
            json.dump(records, f, default=str, indent=2)
    except Exception as e:
        print(f"  ! cache write failed: {e}")

    return _to_df(records, ticker)


if __name__ == "__main__":
    for t in ["AAPL", "MSFT", "JPM"]:
        print(f"\n=== {t} ===")
        df = load_fundamentals(t)
        if df.empty:
            print("  empty")
            continue
        print(f"  shape: {df.shape}, range: {df.index.min().date()} .. {df.index.max().date()}")
        print(f"  columns: {list(df.columns)}")
        print(f"\n  recent fundamentals (4 most recent periods):")
        subset = df.tail(4)[["revenue", "net_margin", "debt_to_equity",
                              "rev_qoq"]].copy() if "revenue" in df.columns else df.tail(4)
        print(subset.round(4).to_string())
