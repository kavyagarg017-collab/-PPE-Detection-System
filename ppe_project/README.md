# Refinery PPE Violation Detector - quick start

1. Train the model ONCE: open train_colab.ipynb in Google Colab (colab.research.google.com > Upload),
   Runtime > Change runtime type > GPU, then Runtime > Run all. It downloads best.pt at the end.
2. Put best.pt in this folder (next to process_video.py).
3. Double-click setup_windows.bat (first time only).
4. Put the client's video in the videos folder. Double-click run_check.bat and type the video name.
5. Results:
   - frame_output/  -> frame-by-frame check (frame_report.csv, violation_frames/, summary.txt)
   - output/        -> final result (snapshots/ with exact second in file name, violations.csv, annotated.mp4)

If class names differ, run:  python -c "from ultralytics import YOLO; print(YOLO('best.pt').names)"
and edit the names in ppe_config.yaml to match.
