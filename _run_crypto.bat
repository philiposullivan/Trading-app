@echo off
cd /d "C:\Users\120377421\Claude\Projects\Trading app"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python

"%PY%" -m pip install -q ccxt > data\_crypto_setup.log 2>&1

echo === CRYPTO TSMOM TREND (bybit spot) === > data\_crypto_output.log
"%PY%" -c "import crypto_trend as t; p=t.fetch_ohlcv_panel(exchange='bybit'); print('fetched', p.shape); t.tsmom_backtest(p); t.sweep(p)" >> data\_crypto_output.log 2>&1

echo. >> data\_crypto_output.log
echo === ALTCOIN CARRY v2 (bybit perps) === >> data\_crypto_output.log
"%PY%" crypto_carry2.py live >> data\_crypto_output.log 2>&1

echo. >> data\_crypto_output.log
echo === DONE === >> data\_crypto_output.log
