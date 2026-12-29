"""Hardware layer for the soap sorter (Raspberry Pi 4), with drop-in simulated versions for testing on a laptop.

Real hardware:
    Servo      MG996R on GPIO18 via the Pi's hardware PWM (rpi-hardware-pwm), gpiozero fallback
    Beam       IR break-beam receiver on GPIO17
    Buttons    START/PAUSE on GPIO24, E-STOP on GPIO25 (to GND, internal pull-ups)
    LEDs       green GPIO22, red GPIO27, yellow GPIO26
    Buzzer     GPIO23
    Camera     Logitech C270 over USB (OpenCV), 1280x720 like the training photos
"""
import platform
import threading
import time

import cv2
import numpy as np


# ---------------------------------------------------------------- servo

def angle_to_us(angle, min_us, max_us):
    return min_us + (max_us - min_us) * max(0.0, min(180.0, angle)) / 180.0


class _ServoBase:
    def __init__(self, min_us=500, max_us=2500, speed_dps=180):
        self.min_us, self.max_us, self.speed = min_us, max_us, speed_dps
        self.angle = None

    def _write(self, angle):
        raise NotImplementedError

    def move_to(self, angle, smooth=True):
        """Move to angle (0-180). Smooth = step at speed_dps so the bar slides instead of being flung."""
        if self.angle is None or not smooth:
            self._write(angle)
        else:
            step = 3.0 if angle > self.angle else -3.0
            delay = abs(step) / self.speed
            a = self.angle
            while abs(angle - a) > abs(step):
                a += step
                self._write(a)
                time.sleep(delay)
            self._write(angle)
        self.angle = angle

    def off(self):
        """Stop sending pulses: the servo goes limp (used by E-STOP)."""


class HardwarePWMServo(_ServoBase):
    """Jitter-free pulses from the Pi 4's PWM block. Needs `dtoverlay=pwm,pin=18,func=2` in config.txt."""

    def __init__(self, channel=0, chip=0, **kw):
        super().__init__(**kw)
        from rpi_hardware_pwm import HardwarePWM
        self.pwm = HardwarePWM(pwm_channel=channel, hz=50, chip=chip)
        self.started = False

    def _write(self, angle):
        duty = angle_to_us(angle, self.min_us, self.max_us) / 20000 * 100  # % of the 20 ms period
        if not self.started:
            self.pwm.start(duty); self.started = True
        else:
            self.pwm.change_duty_cycle(duty)

    def off(self):
        if self.started:
            self.pwm.stop(); self.started = False
        self.angle = None


class GpiozeroServo(_ServoBase):
    """Fallback: software-timed PWM. Works anywhere, but the servo may twitch slightly."""

    def __init__(self, pin=18, **kw):
        super().__init__(**kw)
        from gpiozero import Servo
        self.s = Servo(pin, min_pulse_width=self.min_us / 1e6, max_pulse_width=self.max_us / 1e6)

    def _write(self, angle):
        self.s.value = max(-1.0, min(1.0, angle / 90.0 - 1.0))

    def off(self):
        self.s.detach(); self.angle = None


class SimServo(_ServoBase):
    def _write(self, angle):
        pass

    def move_to(self, angle, smooth=True):
        if self.angle != angle:
            print(f"    [servo] {self.angle if self.angle is not None else '-'} -> {angle:.0f} deg")
        self.angle = angle

    def off(self):
        print("    [servo] OFF (limp)"); self.angle = None


def make_servo(cfg, sim=False):
    s = cfg["servo"]
    kw = dict(min_us=s["min_us"], max_us=s["max_us"], speed_dps=s["speed_dps"])
    if sim:
        return SimServo(**kw)
    if s["driver"] == "hardware":
        try:
            return HardwarePWMServo(channel=s["pwm_channel"], chip=s["pwm_chip"], **kw)
        except Exception as e:  # noqa: BLE001
            print(f"Hardware PWM unavailable ({e}); falling back to gpiozero software PWM.\n"
                  "  Fix: add 'dtoverlay=pwm,pin=18,func=2' to /boot/firmware/config.txt and reboot.")
    return GpiozeroServo(pin=cfg["pins"]["servo"], **kw)


# ---------------------------------------------------------------- inputs / outputs

class PiIO:
    def __init__(self, cfg):
        from gpiozero import LED, Buzzer, Button, DigitalInputDevice
        p = cfg["pins"]
        self.beam = DigitalInputDevice(p["beam"], pull_up=True)
        self.beam_broken_value = cfg["beam_broken_value"]
        self.green, self.red, self.yellow = LED(p["led_green"]), LED(p["led_red"]), LED(p["led_yellow"])
        self.buzzer = Buzzer(p["buzzer"])
        self.start_evt, self.estop_evt = threading.Event(), threading.Event()
        self.start_btn = Button(p["btn_start"], pull_up=True, bounce_time=0.05)
        self.estop_btn = Button(p["btn_estop"], pull_up=True, bounce_time=0.05)
        self.start_btn.when_pressed = self.start_evt.set
        self.estop_btn.when_pressed = self.estop_evt.set

    def bar_present(self):
        return self.beam.value == self.beam_broken_value

    def leds(self, green=False, red=False, yellow=False):
        for led, on in ((self.green, green), (self.red, red), (self.yellow, yellow)):
            led.on() if on else led.off()

    def blink(self, which, on_time=0.25):
        getattr(self, which).blink(on_time=on_time, off_time=on_time)

    def beep(self, seconds=0.15, n=1):
        self.buzzer.beep(on_time=seconds, off_time=seconds, n=n, background=True)

    def close(self):
        self.leds()
        self.buzzer.off()


class SimIO:
    """Prints instead of driving pins. Bar presence comes from the simulated camera."""

    def __init__(self, cfg, camera=None):
        self.camera = camera
        self.start_evt, self.estop_evt = threading.Event(), threading.Event()
        self._state = None

    def bar_present(self):
        return bool(self.camera and self.camera.bar_present())

    def leds(self, green=False, red=False, yellow=False):
        st = "".join(c for c, on in (("G", green), ("R", red), ("Y", yellow)) if on) or "off"
        if st != self._state:
            print(f"    [leds] {st}")
            self._state = st

    def blink(self, which, on_time=0.25):
        print(f"    [leds] {which} blinking")
        self._state = None

    def beep(self, seconds=0.15, n=1):
        print(f"    [buzzer] beep x{n}")

    def close(self):
        pass


# ---------------------------------------------------------------- camera

class Camera:
    """Reads frames in a background thread and keeps only the newest one, so a decision is never made
    on a stale frame sitting in the USB driver's buffer."""

    def __init__(self, index=0, width=1280, height=720):
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_V4L2
        self.cap = cv2.VideoCapture(index, backend)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # C270 does 720p at 30 fps only in MJPG
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index}")
        self.frame, self.t, self.n = None, 0.0, 0
        self.cond = threading.Condition()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()
        if not self.wait_new(0, timeout=5):
            raise RuntimeError("Camera opened but sends no frames")
        h, w = self.frame.shape[:2]
        self.size = (w, h)

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.cond:
                self.frame, self.t, self.n = f, time.monotonic(), self.n + 1
                self.cond.notify_all()

    def wait_new(self, after_n, timeout=1.0):
        """Block until a frame newer than frame number after_n arrives. Returns (n, frame) or None."""
        with self.cond:
            if not self.cond.wait_for(lambda: self.n > after_n, timeout):
                return None
            return self.n, self.frame.copy()

    def latest(self):
        with self.cond:
            return self.n, (None if self.frame is None else self.frame.copy())

    def bar_present(self):
        return False

    def close(self):
        self.running = False
        self.cap.release()


class SimCamera:
    """Plays a list of images as if bars were placed on the tray one at a time:
    each bar is 'on the tray' for hold_s seconds (until the servo removes it), then the tray is empty."""

    def __init__(self, image_paths, fps=15, settle_s=0.4):
        self.paths = list(image_paths)
        self.idx, self.fps, self.settle_s = -1, fps, settle_s
        self.size = (1280, 720)
        self.empty = np.full((720, 1280, 3), (40, 30, 25), np.uint8)  # dark 'leather'
        self.cur, self.placed_at = None, 0.0
        self.n, self.t0 = 0, time.monotonic()

    def place_next(self):
        self.idx += 1
        if self.idx >= len(self.paths):
            return False
        self.cur = cv2.imread(str(self.paths[self.idx]))
        self.placed_at = time.monotonic()
        return True

    def remove(self):
        self.cur = None

    def bar_present(self):
        return self.cur is not None

    def _frame(self):
        if self.cur is None:
            return self.empty.copy()
        f = self.cur.copy()
        if time.monotonic() - self.placed_at < self.settle_s:  # bar still sliding into place
            f = np.roll(f, int(40 * (1 - (time.monotonic() - self.placed_at) / self.settle_s)), axis=1)
        return f

    def wait_new(self, after_n, timeout=1.0):
        time.sleep(1 / self.fps)
        self.n = max(self.n, after_n) + 1
        return self.n, self._frame()

    def latest(self):
        return self.n, self._frame()

    def close(self):
        pass
