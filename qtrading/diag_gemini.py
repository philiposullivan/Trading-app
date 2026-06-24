"""Diagnostic: see what the Gemini API actually returns for our keys / model."""
import os
import sys
from pathlib import Path

# Load env vars from .env
from dotenv import load_dotenv
load_dotenv()

# Read keys directly from .env file (in case env var isn't set)
env_path = Path(".env")
env_keys = []
if env_path.exists():
    for line in env_path.read_text().splitlines():
        if line.startswith("GEMINI_API_KEY=") and not line.startswith("#"):
            v = line.split("=", 1)[1].strip().strip('"').strip("'")
            env_keys.append(v)

# Additional keys are read from .env as GEMINI_API_KEY_2/3/4 (no hardcoded keys).
extra_keys = [os.environ.get(f"GEMINI_API_KEY_{i}", "") for i in range(2, 5)]
extra_keys = [k for k in extra_keys if k]
all_keys = env_keys + extra_keys

try:
    from google import genai
    from google.genai import types
    from pydantic import BaseModel, Field
except Exception as e:
    print(f"FATAL: imports failed: {e}")
    sys.exit(1)


class Sentiment(BaseModel):
    score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    events: list[str]


def test_key(i, k):
    print(f"\n--- KEY #{i}: {k[:8]}...{k[-4:]} ---")
    try:
        c = genai.Client(api_key=k)
    except Exception as e:
        print(f" Client creation failed: {repr(e)}")
        return False

    # 1) list models
    try:
        models = list(c.models.list())
        names = [m.name for m in models]
        print(f" {len(names)} models available")
        # Look for variants of the lite model
        relevant = [n for n in names if "lite" in n.lower() or "flash" in n.lower()]
        print(f" lite/flash models: {relevant[:10]}")
    except Exception as e:
        print(f" list-models FAILED: {repr(e)[:300]}")

    # 2) Try the exact model we configured
    model = "gemini-3.1-flash-lite"
    print(f" testing generate_content with model={model}")
    try:
        r = c.models.generate_content(
            model=model,
            contents=[types.Content(role="user",
                        parts=[types.Part.from_text(text="say OK")])],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
            ),
        )
        print(f"  plain text response OK: {r.text[:50]!r}")
    except Exception as e:
        print(f"  plain text FAILED: {repr(e)[:600]}")
        print(f"  error type: {type(e).__name__}")

    # 3) Try with response_schema (the way gemini_sentiment.py uses it)
    print(f" testing with response_schema=Sentiment")
    try:
        r = c.models.generate_content(
            model=model,
            contents=[types.Content(role="user",
                        parts=[types.Part.from_text(text="Score: bullish")])],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
                response_mime_type="application/json",
                response_schema=Sentiment,
            ),
        )
        print(f"  parsed response OK: score={r.parsed.score} confidence={r.parsed.confidence}")
    except Exception as e:
        print(f"  schema response FAILED: {repr(e)[:600]}")
        print(f"  error type: {type(e).__name__}")

    # 4) Try alternative model names
    alternatives = ["gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-1.5-flash",
                    "gemini-2.5-flash", "gemini-flash-lite-latest"]
    for alt in alternatives:
        try:
            r = c.models.generate_content(
                model=alt,
                contents=[types.Content(role="user",
                            parts=[types.Part.from_text(text="say OK")])],
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
                ),
            )
            print(f"  alt model {alt} OK: {r.text[:50]!r}")
            return True
        except Exception as e:
            print(f"  alt model {alt} FAILED: {repr(e)[:150]}")


def main():
    print(f"Found {len(all_keys)} keys to test")
    for i, k in enumerate(all_keys):
        test_key(i, k)
    print("\nDone.")


if __name__ == "__main__":
    main()
