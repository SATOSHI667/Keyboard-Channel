@echo off
REM Decode a single-phone recording. Usage: run_test.bat data\test.m4a
cd /d "%~dp0"
call venv\Scripts\activate.bat
if "%~1"=="" (
  python src\test_predict.py data\test.m4a
) else (
  python src\test_predict.py %1
)
pause
