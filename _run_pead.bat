@echo off
cd /d "C:\Users\120377421\Claude\Projects\Trading app"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python

echo === PEAD FETCH (real keys from .env) === > data\_pead_output.log
"%PY%" pead_pilot.py fetch >> data\_pead_output.log 2>&1

echo. >> data\_pead_output.log
echo === PEAD IC 42-day drift === >> data\_pead_output.log
"%PY%" pead_pilot.py ic 42 >> data\_pead_output.log 2>&1

echo. >> data\_pead_output.log
echo === PEAD IC 21-day drift === >> data\_pead_output.log
"%PY%" pead_pilot.py ic 21 >> data\_pead_output.log 2>&1

echo. >> data\_pead_output.log
echo === DONE === >> data\_pead_output.log
