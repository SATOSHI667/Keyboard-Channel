@echo off
REM Decode a 3-phone test recording: data\test-left, data\test-front, data\test-right
cd /d "%~dp0"
call venv\Scripts\activate.bat
python src\test_predict_mv.py --base data\test
pause
