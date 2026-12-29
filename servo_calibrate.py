"""Find the tray's FLAT / GOOD / REJECT servo angles and test every part, before running sorter.py.

    python servo_calibrate.py           # laptop + ESP32 on USB (or on the Pi if controller = "pi")
    python servo_calibrate.py --sim     # try the menu without hardware

Commands:
    90        move to angle 90 (any number 0-180)
    + / -     nudge 2 degrees
    f         save current angle as FLAT     (tray level under the camera)
    g         save current angle as GOOD     (tray tilted towards the GOOD bin)
    r         save current angle as REJECT   (tray tilted towards the REJECT bin)
    t         test cycle: flat -> good -> flat -> reject -> flat
    beam      show the IR sensor reading for 10 s (put a bar in front of it)
    buttons   show button presses for 10 s (ESP32: E-STOP / RESUME)
    leds      flash green, red, yellow, then beep
    cam       check the camera resolution and frame rate
    off       release the servo (goes limp)
    q         save to sorter_config.json and quit
"""
import argparse
import json
import time

from esp32_link import make_hardware
from hardware import Camera
from sorter import CONFIG, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    s = cfg["servo"]
    io, servo = make_hardware(cfg, sim=args.sim)
    esp32 = hasattr(io, "link")
    print(__doc__)
    print(f"current: flat {s['flat']}, good {s['good']}, reject {s['reject']}")
    print("Moving to FLAT. Do this before attaching the tray to the horn the first time.")
    angle = s["flat"]
    servo.move_to(angle, smooth=False)

    try:
        while True:
            cmd = input(f"[{angle:.0f} deg] > ").strip().lower()
            if not cmd:
                continue
            if cmd.replace(".", "", 1).isdigit():
                angle = max(0.0, min(180.0, float(cmd))); servo.move_to(angle)
            elif cmd in ("+", "-"):
                angle = max(0.0, min(180.0, angle + (2 if cmd == "+" else -2))); servo.move_to(angle)
            elif cmd in ("f", "g", "r"):
                key = {"f": "flat", "g": "good", "r": "reject"}[cmd]
                s[key] = angle
                print(f"  {key.upper()} = {angle:.0f}")
            elif cmd == "t":
                for a in (s["flat"], s["good"], s["flat"], s["reject"], s["flat"]):
                    servo.move_to(a); time.sleep(s["hold_s"])
                angle = s["flat"]
            elif cmd == "beam":
                print("  put a bar in front of the sensor, then take it away...")
                last, end = None, time.time() + 10
                while time.time() < end:
                    v = io.bar_present()
                    if v != last:
                        raw = f" (ir_raw={io.link.status().get('ir_raw')})" if esp32 else ""
                        print(f"  {'BAR PRESENT' if v else 'clear'}{raw}")
                        last = v
                    time.sleep(0.05)
                if esp32:
                    print("  If it says BAR PRESENT with nothing there, set esp32.ir_active_low to "
                          f"{1 - int(cfg['esp32']['ir_active_low'])} in sorter_config.json and restart.")
                else:
                    print("  If 'BAR PRESENT' shows when the beam is clear, set beam_broken_value to "
                          f"{1 - cfg['beam_broken_value']} in sorter_config.json")
            elif cmd == "buttons":
                io.start_evt.clear(); io.estop_evt.clear()
                end = time.time() + 10
                while time.time() < end:
                    if io.start_evt.is_set():
                        print("  RESUME (servo back on)" if esp32 else "  START pressed"); io.start_evt.clear()
                    if io.estop_evt.is_set():
                        print("  E-STOP (servo released)"); io.estop_evt.clear()
                    time.sleep(0.05)
            elif cmd == "leds":
                for name in ("green", "red", "yellow"):
                    print(f"  {name}"); io.leds(**{name: True}); time.sleep(0.6)
                io.leds(); io.beep(0.2, 2)
            elif cmd == "cam":
                if args.sim:
                    print("  (no camera in --sim)"); continue
                cam = Camera(cfg["camera_index"])
                n0, t0 = cam.latest()[0], time.time()
                time.sleep(2)
                fps = (cam.latest()[0] - n0) / (time.time() - t0)
                print(f"  camera {cam.size[0]}x{cam.size[1]} at {fps:.1f} fps "
                      f"({'OK' if cam.size == (1280, 720) else 'expected 1280x720 - check camera_index'})")
                cam.close()
            elif cmd == "off":
                servo.off()
            elif cmd == "q":
                break
            else:
                print("  unknown command (see list above)")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        user = json.loads(CONFIG.read_text()) if CONFIG.exists() else cfg
        user.setdefault("servo", {}).update({k: s[k] for k in ("flat", "good", "reject")})
        CONFIG.write_text(json.dumps(user, indent=2))
        print(f"saved flat {s['flat']}, good {s['good']}, reject {s['reject']} to {CONFIG.name}")
        servo.move_to(s["flat"], smooth=False); time.sleep(0.3); servo.off()
        io.close()


if __name__ == "__main__":
    main()
