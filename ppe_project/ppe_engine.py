"""Detection engine used by the web app (app.py). Same rules as process_video.py."""
import csv
import os
from collections import defaultdict

import cv2


def hms(sec, sep=":"):
    sec = int(sec)
    return f"{sec // 3600:02d}{sep}{(sec % 3600) // 60:02d}{sep}{sec % 60:02d}"


def center_in_region(item_box, person_box, region):
    x1, y1, x2, y2 = person_box
    h = y2 - y1
    cx = (item_box[0] + item_box[2]) / 2
    cy = (item_box[1] + item_box[3]) / 2
    return x1 <= cx <= x2 and y1 + region[0] * h <= cy <= y1 + region[1] * h


def analyze_video(video_path, model, cfg, out_dir, stride=3, imgsz=960,
                  save_video=False, progress_cb=None, preview_cb=None):
    """Scan a video and save a snapshot at the second each violation is confirmed.

    stride: process every Nth frame (3 = about 3x faster). Returns (rows, info).
    """
    names = model.names
    if cfg["person_class"] not in names.values():
        raise ValueError(
            f"person_class '{cfg['person_class']}' is not a class of this model. "
            f"Model classes: {list(names.values())}")

    snap_dir = os.path.join(out_dir, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    vid_name = os.path.splitext(os.path.basename(video_path))[0]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if save_video:
        writer = cv2.VideoWriter(os.path.join(out_dir, "annotated.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))

    need = max(1, int(round(cfg["violation_seconds"] * fps / stride)))
    missing = defaultdict(int)
    last_reported = {}
    rows = []
    idx = -1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % stride:
            continue
        t = idx / fps

        r = model.track(frame, persist=True, tracker="bytetrack.yaml",
                        conf=cfg["conf"], imgsz=imgsz, verbose=False)[0]
        persons, items, hazards = [], [], []
        if r.boxes is not None and len(r.boxes):
            for b in r.boxes:
                cls = names[int(b.cls)]
                box = b.xyxy[0].tolist()
                if cls == cfg["person_class"]:
                    persons.append((int(b.id) if b.id is not None else -1, box))
                elif cls in cfg.get("hazard_classes", []):
                    hazards.append((cls, box))
                else:
                    items.append((cls, box))

        vis = frame.copy()
        confirmed = []
        for pid, pbox in persons:
            if pid == -1 or (pbox[3] - pbox[1]) < cfg["min_person_height_px"]:
                continue
            cv2.rectangle(vis, (int(pbox[0]), int(pbox[1])), (int(pbox[2]), int(pbox[3])), (0, 200, 0), 2)
            for key, rule in cfg["required_ppe"].items():
                has = any(c in rule["classes"] and center_in_region(bx, pbox, rule["region"])
                          for c, bx in items)
                k = (pid, key)
                if has:
                    missing[k] = 0
                else:
                    missing[k] += 1
                    if missing[k] >= need:
                        confirmed.append((pid, key, rule["label"], pbox))
        for cls, hb in hazards:
            confirmed.append((-2, f"hazard_{cls}", f"HAZARD: {cls}", hb))

        shown = defaultdict(int)   # stack several labels of one person instead of overlapping
        for pid, key, label, box in confirmed:
            p1, p2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
            cv2.rectangle(vis, p1, p2, (0, 0, 255), 3)
            cv2.putText(vis, label, (p1[0], max(20, p1[1] - 8 - 24 * shown[pid])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            shown[pid] += 1
            k = (pid, key)
            if t - last_reported.get(k, -1e9) >= cfg["cooldown_seconds"]:
                last_reported[k] = t
                snap = vis.copy()
                cv2.putText(snap, f"{vid_name}  {hms(t)}  {label}  ID{pid}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                fname = f"{vid_name}_{hms(t, '-')}_{key}_ID{pid}.jpg"
                cv2.imwrite(os.path.join(snap_dir, fname), snap)
                rows.append({"Time": hms(t), "Seconds": round(t, 2), "Frame": idx,
                             "Person ID": pid, "Violation": label, "Snapshot": fname})

        if writer:
            writer.write(vis)
        if preview_cb and (idx // stride) % 5 == 0:
            preview_cb(vis)
        if progress_cb and total:
            progress_cb(min(1.0, idx / total), t, len(rows))

    cap.release()
    if writer:
        writer.release()

    with open(os.path.join(out_dir, "violations.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["Time", "Seconds", "Frame", "Person ID", "Violation", "Snapshot"])
        wr.writeheader()
        wr.writerows(rows)

    return rows, {"fps": fps, "duration": (idx + 1) / fps, "frames": idx + 1, "video": vid_name}
