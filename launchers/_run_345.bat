@echo off
cd /d "C:\Users\120377421\Claude\Projects\Trading app"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
echo === EDGAR FORM-345 BULK PULL (2006-2023, 72 quarterly ZIPs) === > data\_345_output.log
"%PY%" -u edgar345.py >> data\_345_output.log 2>&1
echo === DONE === >> data\_345_output.log
