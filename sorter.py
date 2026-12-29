"""Soap sorter main loop: laptop (C270 + model) with an ESP32 driving the tilting tray.
Also runs on a Raspberry Pi 4 by setting "controller": "pi" in sorter_config.json.

    python sorter.py                       # laptop + ESP32 on USB (port found automatically)
    python sorter.py --sim --images data/good/dove_good data/defective/mysore_defective --max-bars 6
                                           # full dry run: no ESP32, no camera

Cycle: READY -> bar detected by the IR sensor -> wait until the image is still -> classify 3 fresh frames
-> DEFECTIVE if max P(defective) >= threshold -> ESP32 tilts the tray to that bin and back -> wait until clear.
Anything unexpected (camera/model error, bar that won't settle) is treated as DEFECTIVE: fail safe.

Button (on the ESP32): press = E-STOP (servo released at once), press again = RESUME.
A live window shows the camera, the decision and the counts; press q in it to quit.
Settings: sorter_config.json (created on first run; servo angles come from servo_calibrate.py).
"""
import argparse
import copy
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from esp32_link import make_hardware
from hardware import Camera, SimCamera
from predict import SoapClassifier

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "sorter_config.json"
LOGS = HERE / "logs"
IMG_EXT = {".jpg", ".jpeg", ".png"}

DEFAULT_CONFIG = {
    "controller": "esp32",        # "esp32" (laptop + ESP32 over USB) or "pi" (everything on a Raspberry Pi)
    "esp32": {"serial_port": "auto", "ir_active_low": 1, "decision_timeout_s": 6},
    "show_window": True,
    "camera_index": 1,            # the C270 was camera 1 on this laptop (0 = built-in webcam)
    "threshold": 0.30,            # tuned value was 0.43; 0.30 caught the missed Lux chip with no false rejects
    "frames_per_decision": 3,
    "presence": "beam",           # "beam" (IR break-beam) or "camera" (compare with an empty-tray image)
    "beam_broken_value": 1,       # what GPIO17 reads when the beam is blocked; check with servo_calibrate.py
    "pins": {"servo": 18, "beam": 17, "btn_start": 24, "btn_estop": 25,
             "led_green": 22, "led_red": 27, "led_yellow": 26, "buzzer": 23},
    "servo": {"driver": "hardware", "pwm_chip": 0, "pwm_channel": 0, "min_us": 500, "max_us": 2500,
              "speed_dps": 180, "flat": 90, "good": 50, "reject": 130, "hold_s": 0.7},
    "settle": {"min_s": 0.3, "still_mad": 2.0, "still_frames": 3, "timeout_s": 3.0},
    "camera_presence_mad": 8.0,
    "clear_timeout_s": 3.0,
}


class EStop(Exception):
    pass


class Quit(Exception):
    pass


class LiveView:
    """Camera window with the current state, last decision and counts (runs in its own thread;
    all OpenCV window calls stay in that thread)."""

    def __init__(self, cam, sorter):
        import threading
        self.cam, self.sorter = cam, sorter
        self.quit = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        win = "Soap sorter"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 960, 540)
        while not self.quit.is_set():
            n, f = self.cam.latest()
            if f is None:
                time.sleep(0.03); continue
            s = self.sorter
            h, w = f.shape[:2]
            last = s.last
            col = (0, 0, 255) if last and last[0] == "DEFECTIVE" else (0, 200, 0) if last else (200, 200, 200)
            cv2.rectangle(f, (0, 0), (w, 130), (0, 0, 0), -1)
            cv2.putText(f, s.state, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
            if last:
                txt = f"last bar: {last[0]}" + (f"  P(def) {last[1]:.2f}" if last[1] is not None else "")
                cv2.putText(f, txt, (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3)
                cv2.rectangle(f, (0, 0), (w - 1, h - 1), col, 10)
            cv2.putText(f, f"good {s.counts['GOOD']}   rejected {s.counts['DEFECTIVE']}   "
                           f"threshold {s.cfg['threshold']:.2f}", (w - 640, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.imshow(win, f)
            if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
                self.quit.set()
        cv2.destroyAllWindows()


def load_config():
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if CONFIG.exists():
        user = json.loads(CONFIG.read_text())
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    else:
        CONFIG.write_text(json.dumps(cfg, indent=2))
        print(f"wrote default settings to {CONFIG.name}")
    return cfg


def thumb(frame):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (128, 72)).astype(np.float32)


class Sorter:
    def __init__(self, cfg, cam, io, servo, clf, sim=False):
        self.cfg, self.cam, self.io, self.servo, self.clf, self.sim = cfg, cam, io, servo, clf, sim
        self.s = cfg["servo"]
        self.empty_ref = None
        self.counts = {"GOOD": 0, "DEFECTIVE": 0}
        self.state, self.last, self.view = "STARTING", None, None  # shown in the live window
        self.esp32 = hasattr(io, "link")
        LOGS.mkdir(exist_ok=True)
        self.log_path = LOGS / "sort_log.csv"
        if not self.log_path.exists():
            self.log_path.write_text("time,bar,decision,p_max,p_frames,settle_s,infer_ms,cycle_s,reason,image\n")

    # ------------------------------------------------------------ helpers
    def check_estop(self):
        if self.io.estop_evt.is_set():
            raise EStop()
        if self.view and self.view.quit.is_set():
            raise Quit()

    def sleep(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check_estop()
            time.sleep(0.02)

    def bar_present(self):
        if self.cfg["presence"] == "camera" and not self.sim:
            _, f = self.cam.latest()
            return f is not None and np.abs(thumb(f) - self.empty_ref).mean() > self.cfg["camera_presence_mad"]
        return self.io.bar_present()

    def wait_until(self, cond, timeout=None, poll=0.03):
        t0 = time.monotonic()
        while not cond():
            self.check_estop()
            if timeout is not None and time.monotonic() - t0 > timeout:
                return False
            time.sleep(poll)
        return True

    # ------------------------------------------------------------ cycle steps
    def settle(self):
        """Wait until consecutive frames barely change (bar has stopped). Returns seconds waited or None."""
        st = self.cfg["settle"]
        t0 = time.monotonic()
        self.sleep(st["min_s"])
        n, f = self.cam.latest()
        prev, still = thumb(f), 0
        while still < st["still_frames"]:
            self.check_estop()
            if time.monotonic() - t0 > st["timeout_s"]:
                return None
            got = self.cam.wait_new(n, timeout=1.0)
            if got is None:
                return None
            n, f = got
            cur = thumb(f)
            still = still + 1 if np.abs(cur - prev).mean() < st["still_mad"] else 0
            prev = cur
        return time.monotonic() - t0

    def classify(self):
        """Classify N fresh frames; return (decision, p_max, [p...], infer_ms, first_frame)."""
        n, _ = self.cam.latest()
        ps, frames, t0 = [], [], time.perf_counter()
        for _ in range(self.cfg["frames_per_decision"]):
            got = self.cam.wait_new(n, timeout=1.0)
            if got is None:
                raise RuntimeError("camera stopped sending frames")
            n, f = got
            frames.append(f)
            ps.append(self.clf.p_defective(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        ms = (time.perf_counter() - t0) * 1000 / len(ps)
        p_max = max(ps)
        return ("DEFECTIVE" if p_max >= self.cfg["threshold"] else "GOOD"), p_max, ps, ms, frames[0]

    def tilt(self, decision):
        if hasattr(self.servo, "sort"):  # ESP32 runs tilt -> hold -> return itself
            self.servo.sort(decision, check=self.check_estop)
            return
        target = self.s["reject"] if decision == "DEFECTIVE" else self.s["good"]
        self.servo.move_to(target)
        if self.sim:
            self.cam.remove()  # the bar slides off
        self.sleep(self.s["hold_s"])
        self.servo.move_to(self.s["flat"])

    def log(self, bar, decision, p_max, ps, settle_s, ms, cycle_s, reason, frame):
        img = ""
        if frame is not None:
            d = LOGS / "images" / decision.lower()
            d.mkdir(parents=True, exist_ok=True)
            name = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_bar{bar:04d}.jpg"
            cv2.imwrite(str(d / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            img = f"images/{decision.lower()}/{name}"
        with open(self.log_path, "a", newline="") as fh:
            csv.writer(fh).writerow([datetime.now().isoformat(timespec="seconds"), bar, decision,
                                     f"{p_max:.4f}" if p_max is not None else "",
                                     " ".join(f"{p:.3f}" for p in ps),
                                     f"{settle_s:.2f}" if settle_s is not None else "", f"{ms:.0f}",
                                     f"{cycle_s:.2f}", reason, img])

    def sort_one(self, bar):
        """One full cycle for a bar that has just broken the beam."""
        t0 = time.monotonic()
        self.io.leds(yellow=True)
        self.state = f"BAR {bar}: CHECKING"
        reason, ps, p_max, ms, frame = "", [], None, 0.0, None
        settle_s = self.settle()
        try:
            if settle_s is None:
                reason = "did not settle"
                _, frame = self.cam.latest()
                decision = "DEFECTIVE"
            else:
                decision, p_max, ps, ms, frame = self.classify()
        except EStop:
            raise
        except Exception as e:  # noqa: BLE001 - any failure -> reject
            decision, reason = "DEFECTIVE", f"error: {e}"

        if decision == "DEFECTIVE":
            self.io.leds(red=True)
            self.io.beep(0.15, 2)
        else:
            self.io.leds(green=True)
        self.last, self.state = (decision, p_max), f"BAR {bar}: {decision}"
        p_txt = f"P(def) max {p_max:.3f} [{' '.join(f'{p:.2f}' for p in ps)}]" if p_max is not None else ""
        print(f"bar {bar:4d}: {decision:<9} {p_txt}  {reason}".rstrip())
        self.tilt(decision)

        if not self.wait_until(lambda: not self.bar_present(), timeout=self.cfg["clear_timeout_s"]):
            print("  bar still on tray, tilting again")
            self.tilt(decision)
            if not self.wait_until(lambda: not self.bar_present(), timeout=self.cfg["clear_timeout_s"]):
                self.fault("bar stuck on tray - remove it, then press START"
                           + (" (ESP32: press the button twice)" if self.esp32 else ""))
        self.counts[decision] += 1
        cycle = time.monotonic() - t0
        self.log(bar, decision, p_max, ps, settle_s, ms, cycle, reason, frame)
        print(f"          settle {settle_s or 0:.2f}s, {ms:.0f} ms/frame, cycle {cycle:.2f}s   "
              f"(good {self.counts['GOOD']}, rejected {self.counts['DEFECTIVE']})")

    # ------------------------------------------------------------ faults / pause
    def fault(self, msg):
        print(f"FAULT: {msg}")
        self.state = "FAULT: BAR STUCK"
        self.io.leds(); self.io.blink("red"); self.io.blink("yellow"); self.io.beep(0.3, 3)
        self.io.start_evt.clear()
        if not self.sim:  # no START button in simulation
            while not self.io.start_evt.wait(0.1):
                pass
        self.io.start_evt.clear()
        self.io.leds()

    def handle_estop(self):
        self.servo.off()
        self.io.leds(); self.io.blink("red", 0.1); self.io.beep(0.5, 1)
        self.state = "E-STOP"
        print("E-STOP pressed: servo released. Clear the tray and press "
              + ("the button again to resume." if self.esp32 else "START to resume."))
        if self.esp32:  # the ESP32 latches E-STOP itself; wait until it reports RESUME
            while self.io.link.estop:
                if self.view and self.view.quit.is_set():
                    raise Quit()
                time.sleep(0.05)
        else:
            self.io.start_evt.clear()
            while not self.io.start_evt.wait(0.1):
                pass
        self.io.estop_evt.clear(); self.io.start_evt.clear()
        self.io.leds()
        self.servo.move_to(self.s["flat"], smooth=False)
        print("resumed")

    def pause_if_requested(self):
        if self.esp32:  # single button = E-STOP / RESUME only
            self.io.start_evt.clear()
            return
        if self.io.start_evt.is_set():
            self.io.start_evt.clear()
            print("PAUSED - press START to continue")
            self.io.leds(); self.io.blink("yellow", 0.5)
            self.wait_until(self.io.start_evt.is_set)
            self.io.start_evt.clear(); self.io.leds()
            print("running")

    # ------------------------------------------------------------ main loop
    def run(self, max_bars=0, feed=None):
        self.servo.move_to(self.s["flat"], smooth=False)
        time.sleep(0.5)
        if self.cfg["presence"] == "camera" and not self.sim:
            print("Capturing empty-tray reference - keep the tray empty...")
            time.sleep(1.0)
            self.empty_ref = thumb(self.cam.latest()[1])
        if self.bar_present():
            print("Tray not empty - remove the bar.")
            self.io.blink("yellow")
            self.wait_until(lambda: not self.bar_present())
        print(f"READY. threshold {self.cfg['threshold']:.2f}, presence via {self.cfg['presence']}. "
              "Ctrl+C (or q in the window) to quit.")
        bar = 0
        while not max_bars or bar < max_bars:
            try:
                self.io.leds()
                self.pause_if_requested()
                self.state = "READY - place a bar"
                if feed and not feed():  # simulation: put the next image on the tray
                    break
                self.wait_until(self.bar_present)
                bar += 1
                self.sort_one(bar)
                self.io.leds()
            except EStop:
                try:
                    self.handle_estop()
                except Quit:
                    break
            except Quit:
                break
        print(f"\nDone: {bar} bars, good {self.counts['GOOD']}, rejected {self.counts['DEFECTIVE']}. "
              f"Log: {self.log_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="no GPIO/camera: play images as bars on the tray")
    ap.add_argument("--images", nargs="*", default=[], help="(sim) image files or folders to feed")
    ap.add_argument("--max-bars", type=int, default=0)
    ap.add_argument("--model", default=str(HERE / "models" / "soap_cls.onnx"))
    ap.add_argument("--threshold", type=float, help="override sorter_config.json threshold")
    ap.add_argument("--no-window", action="store_true", help="don't show the live camera window")
    ap.add_argument("--verbose", action="store_true", help="print every message from the ESP32")
    args = ap.parse_args()

    cfg = load_config()
    if args.threshold is not None:
        cfg["threshold"] = args.threshold
    clf = SoapClassifier(args.model)
    clf.p_defective(np.zeros((720, 1280, 3), np.uint8))  # warm-up so the first bar isn't slow

    feed = None
    if args.sim:
        paths = []
        for s in args.images:
            p = Path(s)
            paths += sorted(q for q in p.rglob("*") if q.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
        if not paths:
            raise SystemExit("--sim needs --images <files or folders>")
        cam = SimCamera(paths)

        def feed():
            time.sleep(0.3)
            ok = cam.place_next()
            if ok:
                print(f"\n[sim] placing {cam.paths[cam.idx].name}")
            return ok
    else:
        cam = Camera(cfg["camera_index"])
        if cam.size != (1280, 720):
            print(f"WARNING: camera gives {cam.size[0]}x{cam.size[1]}, the model was trained on 1280x720. "
                  "Check camera_index in sorter_config.json.")
    try:
        io, servo = make_hardware(cfg, sim=args.sim, camera=cam, verbose=args.verbose)
    except Exception as e:  # noqa: BLE001
        cam.close()
        raise SystemExit(f"Controller not available: {e}")

    sorter = Sorter(cfg, cam, io, servo, clf, sim=args.sim)
    if cfg["show_window"] and not args.no_window:
        sorter.view = LiveView(cam, sorter)
    try:
        sorter.run(max_bars=args.max_bars, feed=feed)
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        try:
            servo.move_to(cfg["servo"]["flat"], smooth=False)
            time.sleep(0.3)
            servo.off()
        finally:
            io.close()
            cam.close()


if __name__ == "__main__":
    main()
