@echo off
cd /d "C:\Users\120377421\Claude\Projects\Trading app"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
echo === EDGAR FORM-4 PULL (FNSPID slice) === > data\_edgar_output.log
"%PY%" edgar_run.py >> data\_edgar_output.log 2>&1
echo === DONE === >> data\_edgar_output.log
