@echo off
python -m venv venv
call venv\Scripts\activate
pip install -r requirements.txt
echo.
echo Setup done. Put your video in the videos folder, then run run_check.bat
pause
