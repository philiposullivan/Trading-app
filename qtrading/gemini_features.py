"""
Gemini as a deterministic linguistic feature extractor.

The LLM does NOT decide buy/sell. It reads a block of headlines and returns only
integer counts and a sentiment label, forced into a strict shape with a Pydantic
schema (google-genai structured output). This keeps the output black-and-white
so a Random Forest can consume it.

Robustness:
- If there is no API key, or DRY_RUN is on, or the API errors, it falls back to a
  local lexicon counter that produces the same fields deterministically. So the
  whole pipeline runs offline and still generates sensible features.
- A daily call counter (data/usage.json) keeps you under DAILY_CALL_CAP.
"""

from __future__ import annotations

import os
import re
import json
import datetime as dt

from qtrading import config

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None

try:
    from pydantic import BaseModel, Field
    from enum import Enum

    class Sentiment(str, Enum):
        bullish = "bullish"
        bearish = "bearish"
        neutral = "neutral"

    class NewsFeatures(BaseModel):
        confident_word_count: int = Field(ge=0)
        hesitant_word_count: int = Field(ge=0)
        shock_events_mentioned: int = Field(ge=0)
        news_sentiment: Sentiment
    _HAVE_PYDANTIC = True
except Exception:
    _HAVE_PYDANTIC = False


DRY_RUN = os.getenv("DRY_RUN", "").lower() in ("1", "true", "yes")

# --- Lexicons (shared by the LLM prompt and the local fallback) --------------
CONFIDENT_WORDS = [
    "surge", "surges", "surged", "soar", "soars", "record", "shatters",
    "beat", "beats", "jumps", "jump", "rally", "rallies", "gains", "gain",
    "strong", "upgrade", "upgraded", "outperform", "breakthrough", "boom",
    "bullish", "optimistic", "raises", "tops", "rebound", "wins", "high",
]
HESITANT_WORDS = [
    "concern", "concerns", "slump", "slumps", "volatile", "volatility",
    "unclear", "uncertain", "uncertainty", "risk", "risks", "falls", "fall",
    "drop", "drops", "plunge", "plunges", "miss", "misses", "downgrade",
    "weak", "warning", "warns", "cuts", "cut", "lawsuit", "probe", "decline",
    "bearish", "fears", "fear", "selloff", "loss", "losses",
]
SHOCK_WORDS = [
    "ceo", "resign", "resigns", "earnings", "merger", "acquisition", "lawsuit",
    "recall", "bankruptcy", "layoffs", "sec", "investigation", "guidance",
    "split", "dividend", "hack", "breach", "downgrade", "upgrade", "default",
]


def _count(words, text):
    text_l = text.lower()
    total = 0
    for w in words:
        total += len(re.findall(r"\b" + re.escape(w) + r"\b", text_l))
    return total


def local_extract(text):
    """Deterministic, no-API word-count extraction (the fallback and stub)."""
    conf = _count(CONFIDENT_WORDS, text)
    hes = _count(HESITANT_WORDS, text)
    shock = _count(SHOCK_WORDS, text)
    if conf > hes + 1:
        sentiment = "bullish"
    elif hes > conf + 1:
        sentiment = "bearish"
    else:
        sentiment = "neutral"
    return {
        "confident_word_count": conf,
        "hesitant_word_count": hes,
        "shock_events_mentioned": shock,
        "news_sentiment": sentiment,
    }


# --- Daily call accounting ---------------------------------------------------
def _load_usage():
    try:
        return json.loads(config.USAGE_FILE.read_text())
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
        config.USAGE_FILE.write_text(json.dumps(u))
    except Exception:
        pass


def can_call():
    return calls_made_today() < config.DAILY_CALL_CAP


# --- Gemini call -------------------------------------------------------------
_PROMPT = """You are a deterministic linguistic feature extractor for a trading
research dataset. You do NOT give trading advice or opinions. Read the financial
headlines below and count linguistic markers exactly.

Count an occurrence each time a word from these groups appears:
- confident/bullish markers (e.g. surge, soar, record, shatters, beat, rally,
  upgrade, strong, breakthrough, bullish)
- hesitant/bearish markers (e.g. concerns, slump, volatile, unclear, risk,
  plunge, miss, downgrade, weak, lawsuit, bearish, fears)
- shock events (e.g. CEO change, earnings, merger, acquisition, lawsuit,
  recall, bankruptcy, layoffs, SEC, investigation, guidance, hack)

Then classify overall news_sentiment as exactly one of: bullish, bearish, neutral.
Return only the structured fields. Headlines:
---
{headlines}
---"""


def _gemini_extract(text):
    if genai is None or types is None or not _HAVE_PYDANTIC:
        raise RuntimeError("google-genai or pydantic not available")
    client = genai.Client(api_key=config.GEMINI_API_KEY)
    resp = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=[_PROMPT.format(headlines=text[:12000])],
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=NewsFeatures,
        ),
    )
    parsed = getattr(resp, "parsed", None)
    if parsed is not None:
        data = parsed.model_dump() if hasattr(parsed, "model_dump") else dict(parsed)
    else:
        data = json.loads(resp.text)
    sent = data.get("news_sentiment", "neutral")
    sent = getattr(sent, "value", sent)
    return {
        "confident_word_count": int(data["confident_word_count"]),
        "hesitant_word_count": int(data["hesitant_word_count"]),
        "shock_events_mentioned": int(data["shock_events_mentioned"]),
        "news_sentiment": str(sent),
    }


def extract_features(news_text, num_articles, use_llm=True):
    """
    Return the five NEWS feature fields. Tries Gemini when allowed, else uses the
    local deterministic counter. news_volume_24h is always the raw article count.
    """
    base = local_extract(news_text)
    base["news_volume_24h"] = int(num_articles)

    allowed = (use_llm and not DRY_RUN and config.has_api_key()
               and genai is not None and _HAVE_PYDANTIC)
    if allowed and can_call():
        try:
            llm = _gemini_extract(news_text)
            _record_call()
            llm["news_volume_24h"] = int(num_articles)
            return llm
        except Exception as e:
            base["_note"] = f"llm_fallback:{type(e).__name__}"
            return base
    return base
