"""Live webcam test of the soap classifier (laptop + Logitech C270).

    .venv\\Scripts\\python live_test.py                  # camera 0
    .venv\\Scripts\\python live_test.py --camera 1       # if the C270 is not the default camera
    .venv\\Scripts\\python live_test.py --threshold 0.3

Keys (click the video window first):
    q / Esc   quit
    space     pause / resume
    + / -     raise / lower the decision threshold by 0.05
    g         save current frame to captures/good/       (bar you know is good)
    d         save current frame to captures/defective/  (bar you know is defective)
    s         save current frame to captures/unlabelled/
Saved frames are the raw 1280x720 camera image (no overlay), so they can be added to the training
data later. Every save is logged to captures/log.csv with the model's prediction at that moment,
which gives you a live accuracy check: label known bars with g/d and compare.
"""
import argparse
import csv
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from predict import SoapClassifier

HERE = Path(__file__).resolve().parent
CAPTURES = HERE / "captures"


def open_camera(src, width, height):
    src = int(src) if str(src).isdigit() else src
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) else cv2.VideoCapture(src)
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera/video {src!r}. Try --camera 1 (or 2).")
    return cap


def draw_overlay(frame, label, p, p_smooth, thr, fps, paused, counts):
    h, w = frame.shape[:2]
    color = (0, 0, 255) if label == "DEFECTIVE" else (0, 200, 0)
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 12)
    cv2.rectangle(frame, (0, 0), (w, 120), (0, 0, 0), -1)
    cv2.putText(frame, label, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.2, color, 5)
    cv2.putText(frame, f"P(defective) {p_smooth:.2f}  (this frame {p:.2f})  threshold {thr:.2f}",
                (20, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    # probability bar with threshold marker
    x0, x1, y = w - 420, w - 20, 45
    cv2.rectangle(frame, (x0, y - 15), (x1, y + 15), (80, 80, 80), -1)
    cv2.rectangle(frame, (x0, y - 15), (x0 + int((x1 - x0) * p_smooth), y + 15), color, -1)
    tx = x0 + int((x1 - x0) * thr)
    cv2.line(frame, (tx, y - 25), (tx, y + 25), (255, 255, 255), 3)
    info = f"{fps:4.1f} fps   saved: good {counts['good']}  defective {counts['defective']}  other {counts['unlabelled']}"
    cv2.putText(frame, info, (w - 760, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)
    if paused:
        cv2.putText(frame, "PAUSED", (w // 2 - 100, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)
    cv2.putText(frame, "q quit | space pause | +/- threshold | g/d/s save frame",
                (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame


def save_frame(frame_bgr, folder, label, p, thr):
    out_dir = CAPTURES / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".png"
    cv2.imwrite(str(out_dir / name), frame_bgr)
    log = CAPTURES / "log.csv"
    new = not log.exists()
    with open(log, "a", newline="") as fh:
        wr = csv.writer(fh)
        if new:
            wr.writerow(["file", "true_label", "predicted", "p_defective", "threshold"])
        wr.writerow([f"{folder}/{name}", folder, label, f"{p:.4f}", f"{thr:.2f}"])
    print(f"saved {folder}/{name}  (model said {label}, P(def)={p:.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help="camera index, or a video file path")
    ap.add_argument("--model", default=str(HERE / "models" / "soap_cls.onnx"))
    ap.add_argument("--threshold", type=float, help="override the tuned threshold")
    ap.add_argument("--smooth", type=int, default=5, help="average P(defective) over the last N frames")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run until q)")
    ap.add_argument("--no-window", action="store_true", help="print predictions instead of showing video")
    args = ap.parse_args()

    clf = SoapClassifier(args.model)
    if args.threshold is not None:
        clf.threshold = args.threshold
    cap = open_camera(args.camera, args.width, args.height)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Camera opened but returned no frame.")
    h, w = frame.shape[:2]
    print(f"camera frame {w}x{h} | model {Path(args.model).name} | threshold {clf.threshold:.2f}")
    if (w, h) != (1280, 720):
        print(f"WARNING: training images were 1280x720; this camera gives {w}x{h}. "
              "Results may differ - check you are using the C270 (--camera N).")

    hist = deque(maxlen=max(1, args.smooth))
    counts = {k: 0 for k in ("good", "defective", "unlabelled")}
    paused, n, t_last, fps = False, 0, time.perf_counter(), 0.0
    win = "Soap sorter - live test"
    if not args.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280 * 3 // 4, 720 * 3 // 4)

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("no more frames")
                break
            p = clf.p_defective(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hist.append(p)
            p_s = float(np.mean(hist))
            label = "DEFECTIVE" if p_s >= clf.threshold else "GOOD"
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6) if n else 0.0
            t_last, n = now, n + 1
            if args.no_window:
                print(f"frame {n:4d}  {label:<9} P(def) {p_s:.3f} (frame {p:.3f})")

        if args.no_window:
            key = -1
        else:
            cv2.imshow(win, draw_overlay(frame.copy(), label, p, p_s, clf.threshold, fps, paused, counts))
            key = cv2.waitKey(1) & 0xFF
            # window closed with its X button (skip the first frames: a new window can briefly report 0)
            if n > 30 and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break

        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key in (ord("+"), ord("=")):
            clf.threshold = min(0.95, round(clf.threshold + 0.05, 2)); hist.clear()
            print(f"threshold -> {clf.threshold:.2f}")
        elif key in (ord("-"), ord("_")):
            clf.threshold = max(0.05, round(clf.threshold - 0.05, 2)); hist.clear()
            print(f"threshold -> {clf.threshold:.2f}")
        elif key in (ord("g"), ord("d"), ord("s")):
            folder = {"g": "good", "d": "defective", "s": "unlabelled"}[chr(key)]
            save_frame(frame, folder, label, p_s, clf.threshold)
            counts[folder] += 1

        if args.max_frames and n >= args.max_frames:
            break

    cap.release()
    cv2.destroyAllWindows()
    summarise_log()


def summarise_log():
    log = CAPTURES / "log.csv"
    if not log.exists():
        return
    rows = [r for r in csv.DictReader(open(log)) if r["true_label"] in ("good", "defective")]
    if not rows:
        return
    right = sum((r["true_label"] == "defective") == (r["predicted"] == "DEFECTIVE") for r in rows)
    dfc = [r for r in rows if r["true_label"] == "defective"]
    caught = sum(r["predicted"] == "DEFECTIVE" for r in dfc)
    print(f"\nLabelled captures so far (captures/log.csv): {right}/{len(rows)} correct"
          + (f", defective caught {caught}/{len(dfc)}" if dfc else ""))


if __name__ == "__main__":
    main()
