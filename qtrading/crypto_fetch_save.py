"""Fetch crypto OHLCV + funding ONCE on the user's machine and SAVE to CSV so the
sandbox can iterate offline (regime filters, combines, alt signals) without
re-fetching. No API key needed (public market data)."""
from pathlib import Path
from qtrading import crypto_trend as t
from qtrading import crypto_carry as cc

OUT = Path("data/crypto"); OUT.mkdir(parents=True, exist_ok=True)

print("Fetching spot OHLCV (bybit) for trend ...")
px = t.fetch_ohlcv_panel(exchange="bybit")
px.to_csv(OUT / "trend_prices.csv")
print(f"  saved trend_prices.csv {px.shape}")

print("Fetching funding history (bybit perps) ...")
from qtrading import crypto_carry2 as c2
fund = cc.fetch_funding_panel(c2.UNIVERSE, exchange="bybit", days=540)
fund.to_csv(OUT / "funding.csv")
print(f"  saved funding.csv {fund.shape}")
print("DONE")
