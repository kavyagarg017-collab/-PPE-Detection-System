"""Fine-tune YOLO on a PPE dataset (data.yaml from Roboflow / SH17 / your labelled frames).

Usage:
    python train.py --data path/to/data.yaml --epochs 100
Run on Google Colab (free GPU) if you don't have one locally.
"""
import argparse
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--model", default="yolov8m.pt")   # yolov8s.pt if you need more speed
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--imgsz", type=int, default=960)  # higher res helps small items (gloves, goggles)
p.add_argument("--batch", type=int, default=16)
a = p.parse_args()

model = YOLO(a.model)
model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
            patience=25, project="runs", name="ppe")
print("Best weights: runs/ppe/weights/best.pt")
