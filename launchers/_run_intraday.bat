@echo off
cd /d "C:\Users\120377421\Claude\Projects\Trading app"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
echo === INTRADAY CRYPTO (hourly, breadth lever) === > data\_intraday_output.log
"%PY%" -c "import crypto_intraday as t; p=t.fetch_hourly(); p.to_csv('data/crypto/intraday_prices.csv'); print('fetched', p.shape); [t.xs_book(p, lookback=6, hold=6, kind=k, fee=f) for k in ['reversal','momentum'] for f in [0.0, 0.0001, 0.0006]]; t.sweep(p)" >> data\_intraday_output.log 2>&1
echo === DONE === >> data\_intraday_output.log
