"""Scan a video for PPE violations; save a snapshot at the exact second of each violation.

Usage:
    python process_video.py --video site.mp4 --weights runs/ppe/weights/best.pt
Outputs (in --out, default 'output'):
    snapshots/<video>_HH-MM-SS_<item>_ID<n>.jpg
    violations.csv   (timestamp, frame, person id, violation, snapshot file)
    annotated.mp4    (optional, with --save-video)
Works for any video length: frames are streamed, never loaded all at once.
"""
import argparse, csv, os
from collections import defaultdict
import cv2, yaml
from ultralytics import YOLO


def hms(sec):
    sec = int(sec)
    return f"{sec//3600:02d}-{(sec%3600)//60:02d}-{sec%60:02d}"


def center_in_region(item_box, person_box, region):
    x1, y1, x2, y2 = person_box
    h = y2 - y1
    cx = (item_box[0] + item_box[2]) / 2
    cy = (item_box[1] + item_box[3]) / 2
    top, bot = y1 + region[0] * h, y1 + region[1] * h
    return x1 <= cx <= x2 and top <= cy <= bot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", default="ppe_config.yaml")
    ap.add_argument("--out", default="output")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--imgsz", type=int, default=960)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    model = YOLO(args.weights)
    names = model.names

    snap_dir = os.path.join(args.out, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    vid_name = os.path.splitext(os.path.basename(args.video))[0]

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    writer = None
    if args.save_video:
        writer = cv2.VideoWriter(os.path.join(args.out, "annotated.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    csv_f = open(os.path.join(args.out, "violations.csv"), "w", newline="")
    log = csv.writer(csv_f)
    log.writerow(["video_time", "seconds", "frame", "person_id", "violation", "snapshot"])

    need_frames = max(1, int(cfg["violation_seconds"] * fps))
    missing = defaultdict(int)       # (pid, item) -> consecutive frames missing
    first_missing = {}               # (pid, item) -> frame idx where it started
    last_reported = {}               # (pid, item) -> seconds

    results = model.track(source=args.video, stream=True, persist=True,
                          tracker="bytetrack.yaml", conf=cfg["conf"],
                          imgsz=args.imgsz, verbose=False)

    for idx, r in enumerate(results):
        frame = r.orig_img.copy()
        t = idx / fps
        persons, items, hazards = [], [], []

        if r.boxes is not None and len(r.boxes):
            for b in r.boxes:
                cls = names[int(b.cls)]
                box = b.xyxy[0].tolist()
                if cls == cfg["person_class"]:
                    pid = int(b.id) if b.id is not None else -1
                    persons.append((pid, box))
                elif cls in cfg.get("hazard_classes", []):
                    hazards.append((cls, box))
                else:
                    items.append((cls, box))

        found_this_frame = []   # (pid, rule_key, label, person_box)

        for pid, pbox in persons:
            if pid == -1 or (pbox[3] - pbox[1]) < cfg["min_person_height_px"]:
                continue
            cv2.rectangle(frame, tuple(map(int, pbox[:2])), tuple(map(int, pbox[2:])), (0, 200, 0), 2)
            for key, rule in cfg["required_ppe"].items():
                ok = any(c in rule["classes"] and center_in_region(bx, pbox, rule["region"])
                         for c, bx in items)
                k = (pid, key)
                if ok:
                    missing[k] = 0
                    first_missing.pop(k, None)
                else:
                    if missing[k] == 0:
                        first_missing[k] = idx
                    missing[k] += 1
                    if missing[k] >= need_frames:
                        found_this_frame.append((pid, key, rule["label"], pbox))

        for cls, hb in hazards:
            found_this_frame.append((-2, f"hazard_{cls}", f"HAZARD: {cls}", hb))

        for pid, key, label, box in found_this_frame:
            k = (pid, key)
            cv2.rectangle(frame, tuple(map(int, box[:2])), tuple(map(int, box[2:])), (0, 0, 255), 3)
            cv2.putText(frame, label, (int(box[0]), max(20, int(box[1]) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if t - last_reported.get(k, -1e9) >= cfg["cooldown_seconds"]:
                last_reported[k] = t
                start_t = first_missing.get(k, idx) / fps
                snap = frame.copy()
                stamp = f"{vid_name}  {hms(t).replace('-', ':')}  {label}  ID{pid}"
                cv2.putText(snap, stamp, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                fname = f"{vid_name}_{hms(t)}_{key}_ID{pid}.jpg"
                cv2.imwrite(os.path.join(snap_dir, fname), snap)
                log.writerow([hms(t).replace("-", ":"), round(t, 2), idx, pid, label, fname])
                csv_f.flush()
                print(f"[{hms(t)}] {label} (person {pid}) -> {fname}")

        if writer:
            writer.write(frame)

    csv_f.close()
    if writer:
        writer.release()
    print("Done. See", args.out)


if __name__ == "__main__":
    main()
