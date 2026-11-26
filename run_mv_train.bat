@echo off
REM Full 3-phone training pipeline. Put recordings (key-position.wav/m4a) in data\phone-dual first.
cd /d "%~dp0"
call venv\Scripts\activate.bat
echo === 1/3  Sorting recordings into left/front/right ===
python src\sort_recordings.py
echo === 2/3  Building 3-channel spectrograms ===
python src\extract_multiview.py
echo === 3/3  Training the 3-channel model ===
python src\classifier_mv.py --train
echo.
echo Done. Test with run_mv_test.bat (needs data\test-left/front/right)
pause
