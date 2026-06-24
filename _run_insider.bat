@echo off
cd /d "C:\Users\120377421\Claude\Projects\Trading app"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
"%PY%" -m pip install -q lxml html5lib yfinance > data\_insider_setup.log 2>&1
echo === INSIDER SCRAPE (OpenInsider) === > data\_insider_output.log
"%PY%" insider_book.py scrape >> data\_insider_output.log 2>&1
echo. >> data\_insider_output.log
echo === INSIDER CLUSTER BOOK === >> data\_insider_output.log
"%PY%" insider_book.py book >> data\_insider_output.log 2>&1
echo === DONE === >> data\_insider_output.log
