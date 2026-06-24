@echo off
cd /d "C:\Users\120377421\Claude\Projects\Trading app"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python

echo === SETUP (installing deps) === > data\_run_output.log
"%PY%" -m pip install -q pandas numpy scipy ccxt >> data\_run_output.log 2>&1

echo. >> data\_run_output.log
echo === PEAD FETCH (Alpha Vantage earnings) === >> data\_run_output.log
"%PY%" pead_pilot.py fetch >> data\_run_output.log 2>&1

echo. >> data\_run_output.log
echo === PEAD IC (42-day drift) === >> data\_run_output.log
"%PY%" pead_pilot.py ic 42 >> data\_run_output.log 2>&1

echo. >> data\_run_output.log
echo === CRYPTO FUNDING CARRY (live) === >> data\_run_output.log
"%PY%" run_carry_live.py >> data\_run_output.log 2>&1

echo. >> data\_run_output.log
echo === DONE === >> data\_run_output.log
