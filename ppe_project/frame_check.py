"""Frame-by-frame PPE check (no tracking, no time delay) to verify the model first.

Usage:
    python frame_check.py --video site.mp4 --weights runs/ppe/weights/best.pt
    python frame_check.py --video site.mp4 --weights best.pt --step 5      # every 5th frame
    python frame_check.py --video site.mp4 --weights best.pt --start 60 --end 120   # seconds

Outputs (in --out, default 'frame_output'):
    frame_report.csv       one row per person per frame: PPE status for every rule
    violation_frames/      annotated image of every frame that has a violation
    summary.txt            counts per violation type and list of violation seconds
"""
import argparse, csv, os
from collections import Counter
import cv2, yaml
from ultralytics import YOLO


def hms(sec):
    sec = int(sec)
    return f"{sec//3600:02d}:{(sec%3600)//60:02d}:{sec%60:02d}"


def center_in_region(item_box, person_box, region):
    x1, y1, x2, y2 = person_box
    h = y2 - y1
    cx = (item_box[0] + item_box[2]) / 2
    cy = (item_box[1] + item_box[3]) / 2
    return x1 <= cx <= x2 and y1 + region[0] * h <= cy <= y1 + region[1] * h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", default="ppe_config.yaml")
    ap.add_argument("--out", default="frame_output")
    ap.add_argument("--step", type=int, default=1, help="check every Nth frame")
    ap.add_argument("--start", type=float, default=0, help="start second")
    ap.add_argument("--end", type=float, default=None, help="end second")
    ap.add_argument("--imgsz", type=int, default=960)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    model = YOLO(args.weights)
    names = model.names
    rules = cfg["required_ppe"]

    out_img = os.path.join(args.out, "violation_frames")
    os.makedirs(out_img, exist_ok=True)
    vname = os.path.splitext(os.path.basename(args.video))[0]

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = int(args.start * fps)
    last = int(args.end * fps) if args.end else total
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)

    f = open(os.path.join(args.out, "frame_report.csv"), "w", newline="")
    wr = csv.writer(f)
    wr.writerow(["frame", "time", "seconds", "person_no", "person_conf"]
                + [f"{k}_present" for k in rules] + ["violations"])

    counts, bad_seconds = Counter(), set()
    idx = first
    while idx < last:
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - first) % args.step:
            idx += 1
            continue

        t = idx / fps
        r = model.predict(frame, conf=cfg["conf"], imgsz=args.imgsz, verbose=False)[0]
        persons, items = [], []
        for b in r.boxes:
            cls, box = names[int(b.cls)], b.xyxy[0].tolist()
            if cls == cfg["person_class"]:
                persons.append((box, float(b.conf)))
            else:
                items.append((cls, box))

        vis = frame.copy()
        frame_bad = False
        for n, (pbox, pconf) in enumerate(persons, 1):
            if (pbox[3] - pbox[1]) < cfg["min_person_height_px"]:
                continue
            status, missing = [], []
            for key, rule in rules.items():
                present = any(c in rule["classes"] and center_in_region(bx, pbox, rule["region"])
                              for c, bx in items)
                status.append(int(present))
                if not present:
                    missing.append(rule["label"])
                    counts[rule["label"]] += 1
            wr.writerow([idx, hms(t), round(t, 2), n, round(pconf, 2)] + status + ["; ".join(missing)])

            colour = (0, 0, 255) if missing else (0, 200, 0)
            p1, p2 = tuple(map(int, pbox[:2])), tuple(map(int, pbox[2:]))
            cv2.rectangle(vis, p1, p2, colour, 3 if missing else 2)
            for j, m in enumerate(missing):
                cv2.putText(vis, m, (p1[0], max(20, p1[1] - 8 - 22 * j)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            frame_bad |= bool(missing)

        for c, bx in items:  # draw detected PPE in blue so you can judge the model
            cv2.rectangle(vis, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (255, 120, 0), 1)
            cv2.putText(vis, c, (int(bx[0]), int(bx[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 120, 0), 1)

        if frame_bad:
            bad_seconds.add(int(t))
            cv2.putText(vis, f"{vname}  frame {idx}  {hms(t)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.imwrite(os.path.join(out_img, f"{vname}_f{idx:07d}_{hms(t).replace(':', '-')}.jpg"), vis)

        if idx % 100 == 0:
            print(f"frame {idx}/{last}  ({hms(t)})")
        idx += 1

    f.close()
    cap.release()
    with open(os.path.join(args.out, "summary.txt"), "w") as s:
        s.write("Violation counts (person-frames):\n")
        for k, v in counts.most_common():
            s.write(f"  {k}: {v}\n")
        s.write("\nSeconds with at least one violation:\n  "
                + ", ".join(hms(x) for x in sorted(bad_seconds)) + "\n")
    print("Done. See", args.out)


if __name__ == "__main__":
    main()
