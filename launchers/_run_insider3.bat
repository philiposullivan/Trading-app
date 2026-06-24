@echo off
cd /d "C:\Users\120377421\Claude\Projects\Trading app"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
"%PY%" -m pip install -q lxml beautifulsoup4 yfinance selenium > data\_insider_setup.log 2>&1
echo === INSIDER SCRAPE (bs4 tinytable) === > data\_insider_output.log
"%PY%" insider_scrape2.py >> data\_insider_output.log 2>&1
echo. >> data\_insider_output.log
echo === INSIDER CLUSTER BOOK === >> data\_insider_output.log
"%PY%" insider_book.py book >> data\_insider_output.log 2>&1
echo === DONE === >> data\_insider_output.log
