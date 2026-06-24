@echo off
cd /d "C:\Users\120377421\Claude\Projects\Trading app"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
echo === FETCH+SAVE CRYPTO DATA === > data\_fetch_output.log
"%PY%" crypto_fetch_save.py >> data\_fetch_output.log 2>&1
echo === DONE === >> data\_fetch_output.log
