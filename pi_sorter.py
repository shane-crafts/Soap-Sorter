"""Simple soap sorter for the Raspberry Pi 4: camera + model + one servo. No IR sensor, LEDs or buttons.

The camera is checked continuously. As soon as the model calls the bar DEFECTIVE (P(defective) >= threshold
on `confirm_frames` frames in a row), the servo swings to the reject angle, holds, and returns to rest.
Good bars: the servo does nothing.

    python pi_sorter.py                 # run (Ctrl+C to stop)
    python pi_sorter.py --threshold 0.4 # override the threshold for this run
    python pi_sorter.py --calibrate     # move the servo by hand and save the rest / reject angles
    python pi_sorter.py --test-servo    # swing rest -> reject -> rest once

Empty-tray check (optional, on by default): at start-up a picture of the EMPTY tray is taken. The model is
only run while the image differs from it, so an empty tray can never trigger the servo. Start with the tray
empty, or set "presence_check": false in pi_sorter_config.json.

Every rejection is logged to logs/reject_log.csv with the frame saved in logs/images/defective/.
"""
import argparse
import copy
import csv
import json
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from hardware import Camera, make_servo
from predict import SoapClassifier

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "pi_sorter_config.json"
LOGS = HERE / "logs"

DEFAULT_CONFIG = {
    "camera_index": 0,
    "web_port": 8000,           # live view at http://soap-sorter.local:8000 (0 = off)
    "threshold": 0.30,         # DEFECTIVE if P(defective) >= this
    "confirm_frames": 2,        # consecutive DEFECTIVE frames needed before the servo moves
    "presence_check": True,     # only classify when the image differs from the empty-tray picture
    "presence_mad": 8.0,        # mean pixel difference (0-255) that counts as "something on the tray"
    "cooldown_s": 1.0,          # after a rejection, minimum wait before the next one can trigger
    "clear_timeout_s": 5.0,     # after a rejection, wait up to this long for the tray to be empty again
    "servo": {"driver": "hardware", "pwm_chip": 0, "pwm_channel": 0, "min_us": 500, "max_us": 2500,
              "speed_dps": 360, "rest": 90, "reject": 150, "hold_s": 0.8},
    "pins": {"servo": 18},      # only used by the gpiozero fallback driver
}


def load_config():
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if CONFIG.exists():
        for k, v in json.loads(CONFIG.read_text()).items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    else:
        save_config(cfg)
        print(f"wrote default settings to {CONFIG.name}")
    return cfg


def save_config(cfg):
    CONFIG.write_text(json.dumps(cfg, indent=2))


def thumb(frame):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (128, 72)).astype(np.float32)


def reject(servo, s):
    servo.move_to(s["reject"])
    time.sleep(s["hold_s"])
    servo.move_to(s["rest"])


def log_reject(n, p, frame):
    d = LOGS / "images" / "defective"
    d.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{n:04d}.jpg"
    cv2.imwrite(str(d / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    path = LOGS / "reject_log.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "reject_no", "p_defective", "image"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), n, f"{p:.4f}", f"images/defective/{name}"])


PAGE = b"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Soap sorter</title><style>body{margin:0;background:#111;display:flex;height:100vh;align-items:center;
justify-content:center}img{max-width:100%;max-height:100%}</style><img src=/stream alt="live view">"""


def annotate(frame, status, threshold):
    f = cv2.resize(frame, (960, 540))
    state, p = status["state"], status["p"]
    col = (0, 0, 255) if state in ("DEFECTIVE", "REJECTING") else (0, 200, 0) if state == "GOOD" else (200, 200, 200)
    cv2.rectangle(f, (0, 0), (960, 90), (0, 0, 0), -1)
    cv2.putText(f, state, (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3)
    cv2.putText(f, f"P(defective) {p:.3f}" if p is not None else "P(defective) -", (15, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(f, f"rejected {status['rejects']}   threshold {threshold:.2f}", (560, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if state in ("DEFECTIVE", "REJECTING", "GOOD"):
        cv2.rectangle(f, (0, 0), (959, 539), col, 8)
    return f


def start_web(cam, status, threshold, port):
    """Serve the annotated camera feed as MJPEG, viewable in any browser on the same network."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(PAGE)))
                self.end_headers()
                self.wfile.write(PAGE)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                n = 0
                try:
                    while True:
                        got = cam.wait_new(n, timeout=2.0)
                        if got is None:
                            continue
                        n, frame = got
                        ok, jpg = cv2.imencode(".jpg", annotate(frame, status, threshold),
                                               [cv2.IMWRITE_JPEG_QUALITY, 75])
                        if ok:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpg)).encode() + b"\r\n\r\n" + jpg.tobytes() + b"\r\n")
                        time.sleep(0.08)  # about 10 fps, leaves the CPU for the model
                except (BrokenPipeError, ConnectionError):
                    return
            else:
                self.send_error(404)

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Live view: http://soap-sorter.local:{port}")


def run(cfg, servo, clf):
    s = cfg["servo"]
    cam = Camera(cfg["camera_index"])
    status = {"state": "STARTING", "p": None, "rejects": 0}
    try:
        if cam.size != (1280, 720):
            print(f"WARNING: camera gives {cam.size[0]}x{cam.size[1]}; the model was trained on 1280x720.")
        if cfg["web_port"]:
            start_web(cam, status, cfg["threshold"], cfg["web_port"])
        if not cfg.get("view_only"):
            servo.move_to(s["rest"], smooth=False)
        empty_ref = None
        if cfg["presence_check"]:
            print("Taking empty-tray picture - keep the tray EMPTY...")
            status["state"] = "TAKING EMPTY-TRAY PICTURE"
            time.sleep(1.5)
            empty_ref = thumb(cam.latest()[1])

        def present(frame):
            return empty_ref is None or np.abs(thumb(frame) - empty_ref).mean() > cfg["presence_mad"]

        print(f"READY. Reject if P(defective) >= {cfg['threshold']:.2f} on {cfg['confirm_frames']} frames in a row. "
              "Ctrl+C to stop.")
        n_frame, streak, rejects, was_present = 0, 0, 0, False
        while True:
            got = cam.wait_new(n_frame, timeout=2.0)
            if got is None:
                raise RuntimeError("camera stopped sending frames")
            n_frame, frame = got

            if not present(frame):
                if was_present:
                    print("tray empty")
                was_present, streak = False, 0
                status.update(state="NO BAR", p=None)
                continue
            if not was_present:
                print("bar detected")
                was_present = True

            p = clf.p_defective(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            streak = streak + 1 if p >= cfg["threshold"] else 0
            status.update(state="DEFECTIVE" if p >= cfg["threshold"] else "GOOD", p=p)
            print(f"  P(defective) {p:.3f} {'DEFECTIVE' if p >= cfg['threshold'] else 'good'}")
            if streak < cfg["confirm_frames"]:
                continue
            if cfg.get("view_only"):
                continue  # view-only: show the real GOOD / DEFECTIVE label but never touch the servo

            rejects += 1
            print(f">>> DEFECTIVE (P={p:.3f}) - rejecting #{rejects}")
            status.update(state="REJECTING", p=p, rejects=rejects)
            reject(servo, s)
            log_reject(rejects, p, frame)
            streak = 0
            status["state"] = "WAITING FOR TRAY TO CLEAR"
            # don't re-trigger on the same bar: wait for the cooldown, then until the tray is empty (or timeout)
            time.sleep(cfg["cooldown_s"])
            if empty_ref is not None:
                t0 = time.monotonic()
                while time.monotonic() - t0 < cfg["clear_timeout_s"]:
                    n_frame, frame = cam.latest()
                    if frame is not None and not present(frame):
                        break
                    time.sleep(0.05)
                else:
                    print("  bar still in view after rejecting - check the servo arm / angle")
    finally:
        cam.close()


def calibrate(cfg, servo):
    s = cfg["servo"]
    angle = s["rest"]
    servo.move_to(angle, smooth=False)
    print(f"Servo at {angle}. Type an angle (0-180), + / - (5 deg steps), "
          "'r' = save as REST, 'd' = save as REJECT, 't' = test swing, 'q' = save & quit")
    while True:
        cmd = input(f"[{angle}] > ").strip().lower()
        if cmd == "q":
            save_config(cfg)
            print(f"saved: rest {s['rest']}, reject {s['reject']}")
            return
        if cmd in ("+", "-"):
            angle = max(0, min(180, angle + (5 if cmd == "+" else -5)))
        elif cmd == "r":
            s["rest"] = angle; print(f"rest = {angle}"); continue
        elif cmd == "d":
            s["reject"] = angle; print(f"reject = {angle}"); continue
        elif cmd == "t":
            servo.move_to(s["rest"]); reject(servo, s); angle = s["rest"]; continue
        else:
            try:
                angle = max(0, min(180, int(cmd)))
            except ValueError:
                print("?"); continue
        servo.move_to(angle)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threshold", type=float, help="override the threshold for this run")
    ap.add_argument("--model", default=str(HERE / "models" / "soap_cls.onnx"))
    ap.add_argument("--view-only", action="store_true",
                    help="live view with real GOOD / DEFECTIVE labels, but the servo never moves and nothing is logged")
    ap.add_argument("--calibrate", action="store_true", help="set the servo rest / reject angles")
    ap.add_argument("--test-servo", action="store_true", help="swing rest -> reject -> rest once and exit")
    args = ap.parse_args()

    cfg = load_config()
    if args.threshold is not None:
        cfg["threshold"] = args.threshold
    cfg["view_only"] = args.view_only
    servo = make_servo(cfg)
    try:
        if args.calibrate:
            calibrate(cfg, servo)
        elif args.test_servo:
            servo.move_to(cfg["servo"]["rest"], smooth=False); time.sleep(0.5)
            reject(servo, cfg["servo"]); time.sleep(0.3)
        else:
            clf = SoapClassifier(args.model)
            clf.p_defective(np.zeros((720, 1280, 3), np.uint8))  # warm-up so the first bar isn't slow
            run(cfg, servo, clf)
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        try:
            if not cfg["view_only"]:
                servo.move_to(cfg["servo"]["rest"], smooth=False)
                time.sleep(0.3)
        finally:
            servo.off()


if __name__ == "__main__":
    main()
