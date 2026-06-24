"""
Central configuration for the paper-trading / data-collection bot.

Everything tunable lives here. Values are read from the .env file when present,
otherwise sensible defaults are used. Nothing in this file is secret except the
API key, which is never hard-coded (it is read from .env via python-dotenv).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Workspace root (one level up from the qtrading/ package directory).
# All data lives relative to the project root, not the package directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _get(name, default):
    val = os.getenv(name)
    return val if val not in (None, "") else default


def _get_float(name, default):
    try:
        return float(_get(name, default))
    except (TypeError, ValueError):
        return float(default)


def _get_int(name, default):
    try:
        return int(float(_get(name, default)))
    except (TypeError, ValueError):
        return int(default)


def _get_bool(name, default):
    val = _get(name, None)
    if val is None:
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "y", "on")


# --- Gemini ------------------------------------------------------------------
GEMINI_API_KEY = _get("GEMINI_API_KEY", "")
# As of mid-2026 the free multimodal default is gemini-3-flash.
# Change this in .env if your key has access to a different model.
GEMINI_MODEL = _get("GEMINI_MODEL", "gemini-3-flash")
# Daily safety cap on API calls. Free tier is well above this; we stay safe.
DAILY_CALL_CAP = _get_int("DAILY_CALL_CAP", 400)

# --- Alpha Vantage (optional news source) ------------------------------------
# Free NEWS_SENTIMENT endpoint supports historical date ranges. Free tier is
# 25 requests/day and 5/minute, but each call returns up to ~1000 articles.
ALPHAVANTAGE_API_KEY = _get("ALPHAVANTAGE_API_KEY", "")
AV_LOOKBACK_DAYS = _get_int("AV_LOOKBACK_DAYS", 90)
AV_DAILY_CALL_CAP = _get_int("AV_DAILY_CALL_CAP", 25)
AV_ARTICLES_PER_CALL = _get_int("AV_ARTICLES_PER_CALL", 1000)


def has_alphavantage():
    return bool(ALPHAVANTAGE_API_KEY and ALPHAVANTAGE_API_KEY.strip())

# --- Watchlist (ticker buckets) ---------------------------------------------
# Diverse tickers grouped by behaviour so the Random Forest can learn that the
# same feature value means different things across asset types. asset_category
# is written into the dataset as a feature.
WATCHLIST = {
    "AAPL": "mega_cap_tech",
    "MSFT": "mega_cap_tech",
    "NVDA": "mega_cap_tech",
    "GOOGL": "mega_cap_tech",
    "AMZN": "mega_cap_tech",
    "META": "mega_cap_tech",
    "TSLA": "high_volatility_growth",
    "COIN": "high_volatility_growth",
    "PLTR": "high_volatility_growth",
    "MARA": "high_volatility_growth",
    "KO": "defensive_value",
    "PG": "defensive_value",
    "JNJ": "defensive_value",
    "PEP": "defensive_value",
    "MCD": "defensive_value",
    "WMT": "defensive_value",
    "BTC-USD": "crypto",
    "ETH-USD": "crypto",
    "SOL-USD": "crypto",
    "DOGE-USD": "crypto",
}

# Optional override from .env: comma-separated tickers (category falls back to
# "unknown" for anything not in WATCHLIST above).
_env_tickers = _get("WATCHLIST", "")
if _env_tickers:
    tickers = [t.strip().upper() for t in _env_tickers.split(",") if t.strip()]
    WATCHLIST = {t: WATCHLIST.get(t, "unknown") for t in tickers}


def category_for(ticker):
    return WATCHLIST.get(ticker.upper(), "unknown")


# --- Trade / label rules -----------------------------------------------------
# A sample is labelled target_hit=1 if price rises by TAKE_PROFIT_PCT within
# HORIZON_DAYS before falling by STOP_LOSS_PCT.
# NOTE: starter defaults below are deliberately reachable so the dataset is not
# all zeros. The original "+25% in 3 days" idea is very aggressive and almost
# never triggers for non-crypto assets -- set it in .env to test that variant.
TAKE_PROFIT_PCT = _get_float("TAKE_PROFIT_PCT", 10.0)
STOP_LOSS_PCT = _get_float("STOP_LOSS_PCT", 7.0)
HORIZON_DAYS = _get_int("HORIZON_DAYS", 5)
CONFIDENCE_THRESHOLD = _get_int("CONFIDENCE_THRESHOLD", 50)
POSITION_SIZE_USD = _get_float("POSITION_SIZE_USD", 1000.0)

# --- Backtest sampling -------------------------------------------------------
BACKTEST_PERIOD = _get("BACKTEST_PERIOD", "2y")   # how far back to pull history
BACKTEST_STEP_DAYS = _get_int("BACKTEST_STEP_DAYS", 1)  # sample every N trading days

# --- FNSPID local dataset (offline price + news) -----------------------------
# Point this at the downloaded FNSPID folder. When present, price data is read
# from local per-ticker files (no network) and news can be extracted from the
# bundled archive instead of an API.
FNSPID_DIR = Path(_get("FNSPID_DIR", str(PROJECT_ROOT / "FNSPID")))
FNSPID_PRICE_DIR = FNSPID_DIR / "Stock_price" / "full_history"
FNSPID_NEWS_CSV = FNSPID_DIR / "Stock_news" / "nasdaq_exteral_data.csv"
# auto = use FNSPID local files when available, else fall back to yfinance.
PRICE_SOURCE = _get("PRICE_SOURCE", "auto")  # auto | fnspid | yfinance

# --- Evaluation / simulation -------------------------------------------------
_eval = _get("EVAL_TICKERS", "")
EVAL_TICKERS = ([t.strip().upper() for t in _eval.split(",") if t.strip()]
                if _eval else
                ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "KO", "JNJ",
                 "PG", "WMT", "JPM", "XOM"])
EVAL_HORIZONS = [int(x) for x in _get("EVAL_HORIZONS", "1,2,5,10").split(",")]
# Per-horizon target/stop scale with sqrt(horizon), so each horizon has a
# reachable, learnable target instead of one fixed percent that is impossible
# at 1 day and trivial at 2 weeks. tp(h) = EVAL_TP_BASE*sqrt(h).
EVAL_TP_BASE = _get_float("EVAL_TP_BASE", 2.5)
EVAL_SL_BASE = _get_float("EVAL_SL_BASE", 2.0)
# Most-recent slice held out for out-of-sample testing.
TEST_DAYS = _get_int("TEST_DAYS", 365)
SIM_STAKE_EUR = _get_float("SIM_STAKE_EUR", 100.0)
# Years to test in the regime stress test (each trains only on prior data).
REGIME_YEARS = [int(x) for x in _get("REGIME_YEARS", "2015,2018,2022,2023").split(",")]
# Broad-market proxy for regime detection (must have an FNSPID price file).
REGIME_PROXY = _get("REGIME_PROXY", "SPY")

# Wide, liquid, diversified universe for the walk-forward backtest. Tickers not
# present in your FNSPID folder are skipped automatically. Use
# fnspid.liquid_universe() to auto-expand to hundreds by liquidity.
DEFAULT_UNIVERSE = [
    # mega/large-cap tech
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "AVGO", "ORCL", "CRM",
    "ADBE", "CSCO", "INTC", "AMD", "QCOM", "TXN", "IBM", "NOW", "INTU",
    # consumer
    "KO", "PEP", "PG", "WMT", "MCD", "COST", "HD", "NKE", "SBUX", "TGT",
    "LOW", "DIS", "CL", "KMB",
    # health
    "JNJ", "UNH", "PFE", "MRK", "ABBV", "TMO", "ABT", "LLY", "BMY", "AMGN",
    "GILD", "CVS",
    # financials
    "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP", "BLK", "SCHW", "USB",
    # energy / materials / utilities
    "XOM", "CVX", "COP", "SLB", "EOG", "PSX", "LIN", "FCX", "NEM", "SO", "DUK",
    # industrials
    "BA", "CAT", "GE", "HON", "UPS", "UNP", "MMM", "LMT", "RTX", "DE",
    # comm / growth / volatile
    "T", "VZ", "CMCSA", "NFLX", "TSLA", "COIN", "PLTR", "SHOP", "UBER", "ABNB",
]
_uni = _get("UNIVERSE", "")
if _uni:
    DEFAULT_UNIVERSE = [t.strip().upper() for t in _uni.split(",") if t.strip()]

# --- Charts ------------------------------------------------------------------
CHART_SHOW_VOLUME = _get_bool("CHART_SHOW_VOLUME", True)
CHART_MAVS = (10, 20, 50)  # moving averages drawn on charts
# (label, yfinance period, yfinance interval, tail bars [0 = all])
CHART_TIMEFRAMES = [
    ("1_month", "1mo", "1d", 0),
    ("1_week", "7d", "1h", 0),
    ("1_day", "2d", "15m", 0),
    ("1_hour", "1d", "5m", 24),
]

# --- Paths -------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
CHART_DIR = DATA_DIR / "charts"
# The labelled training set / trades log that feeds the Random Forest.
TRAINING_CSV = DATA_DIR / "trades_log.csv"
PENDING_CSV = DATA_DIR / "pending_samples.csv"
USAGE_FILE = DATA_DIR / "usage.json"
AV_USAGE_FILE = DATA_DIR / "av_usage.json"
MODEL_FILE = DATA_DIR / "random_forest.joblib"

# Cap rows read from a (possibly huge, e.g. FNSPID 15M-row) news CSV.
HISTORICAL_NEWS_MAX_ROWS = _get_int("HISTORICAL_NEWS_MAX_ROWS", 200000)

# Historical news CSV (Kaggle-style: columns headline,date,stock). Drop a real
# downloaded dataset here, or let the tool generate a mock one to run offline.
HISTORICAL_NEWS_CSV = Path(_get("HISTORICAL_NEWS_CSV",
                               str(DATA_DIR / "historical_news.csv")))

for _d in (DATA_DIR, CHART_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Misc --------------------------------------------------------------------
NEWS_LIMIT = _get_int("NEWS_LIMIT", 15)
ALLOW_SHORTS = _get_bool("ALLOW_SHORTS", False)  # long-only prototype by default


def has_api_key():
    return bool(GEMINI_API_KEY and GEMINI_API_KEY.strip())
