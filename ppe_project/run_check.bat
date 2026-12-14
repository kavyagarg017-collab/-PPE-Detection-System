@echo off
call venv\Scripts\activate
set /p VID="Video file name inside videos folder (example site.mp4): "
python frame_check.py --video videos\%VID% --weights best.pt --step 5
python process_video.py --video videos\%VID% --weights best.pt --save-video
echo.
echo Done. Check frame_output and output folders.
pause
