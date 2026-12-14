# Refinery PPE Violation Detector

Detects Personal Protective Equipment (PPE) violations in refinery videos using a YOLO model (Ultralytics). It checks the video frame by frame, saves snapshots of violations with the exact time, and produces an annotated video and reports.

## Features

- Frame-by-frame PPE check on any video
- Snapshots named with the exact second of the violation
- CSV reports of all violations
- Annotated output video with detection boxes
- Windows one-click setup and run scripts

## Project Files

| File / Folder | Purpose |
|---|---|
| `train_colab.ipynb` | Trains the model in Google Colab and downloads `best.pt` |
| `best.pt` | Trained model weights (place next to `process_video.py`) |
| `process_video.py` | Main script that processes the video |
| `ppe_config.yaml` | Class names and detection settings |
| `setup_windows.bat` | One-time setup (installs requirements) |
| `run_check.bat` | Runs the check on a video |
| `videos/` | Put the client's input videos here |
| `frame_output/` | Frame-by-frame check results |
| `output/` | Final results |

## Quick Start

### 1. Train the model (once only)
1. Open `train_colab.ipynb` in Google Colab (colab.research.google.com > Upload).
2. Go to **Runtime > Change runtime type > GPU**.
3. Click **Runtime > Run all**.
4. At the end, it downloads `best.pt`.

### 2. Add the model
Put `best.pt` in this folder, next to `process_video.py`.

### 3. Set up (first time only)
Double-click `setup_windows.bat`.

### 4. Run on a video
1. Put the client's video in the `videos` folder.
2. Double-click `run_check.bat`.
3. Type the video file name when asked (for example `site1.mp4`).

## Results

**`frame_output/`: frame-by-frame check**
- `frame_report.csv`: result for every frame
- `violation_frames/`: frames where a violation was found
- `summary.txt`: short summary of the check

**`output/`: final result**
- `snapshots/`: violation images, with the exact second in the file name
- `violations.csv`: list of all violations
- `annotated.mp4`: video with detection boxes drawn

## Configuration

If your model's class names differ from the ones in `ppe_config.yaml`, print them with:

```
python -c "from ultralytics import YOLO; print(YOLO('best.pt').names)"
```

Then edit the names in `ppe_config.yaml` to match exactly.

## Requirements

- Windows 10/11
- Python 3.9 or newer
- Packages installed automatically by `setup_windows.bat` (including `ultralytics`)
- Google account (for training in Colab)

## Troubleshooting

- **`best.pt` not found:** make sure it is in the same folder as `process_video.py`.
- **No violations detected / wrong labels:** check that class names in `ppe_config.yaml` match the model.
- **Video not found:** confirm the file is inside `videos/` and you typed the full name with extension.
