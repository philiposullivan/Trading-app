"""One-command LIVE crypto funding-carry pull + backtest (run on your machine).

    pip install ccxt
    python run_carry_live.py

Pulls real funding-rate history (public, no API key) for a basket of liquid
perps, runs the delta-neutral carry backtest, and gates it. Edit SYMBOLS /
EXCHANGE / DAYS as you like. The sandbox blocks exchange endpoints, so this is a
user-machine script; crypto_carry.py's logic is already validated offline.
"""
from qtrading import crypto_carry as cc

EXCHANGE = "bybit"          # or "binanceusdm", "okx"
DAYS = 365
SYMBOLS = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT",
           "DOGE/USDT:USDT", "BNB/USDT:USDT", "ADA/USDT:USDT", "LINK/USDT:USDT",
           "AVAX/USDT:USDT", "LTC/USDT:USDT", "DOT/USDT:USDT", "TRX/USDT:USDT"]

if __name__ == "__main__":
    print(f"Pulling funding history: {len(SYMBOLS)} perps on {EXCHANGE}, {DAYS}d...")
    panel = cc.fetch_funding_panel(SYMBOLS, exchange=EXCHANGE, days=DAYS)
    print(f"got {panel.shape[1]} symbols x {panel.shape[0]} funding intervals")
    cc.run_backtest(panel)
    print("\nIf this PASSES the gate, paste the output back and it goes straight")
    print("into combine_engine.py as the next uncorrelated book.")
