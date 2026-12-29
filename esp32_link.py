"""Laptop side of the laptop + ESP32 setup: talks to firmware/src/main.cpp over USB serial.

The ESP32 drives the servo, reads the IR sensor and the button, and handles E-STOP and the link watchdog
on its own. This module gives sorter.py the same io / servo interface it uses for the Pi and the simulation.
"""
import threading
import time

from hardware import PiIO, SimIO, SimServo, _ServoBase, make_servo

ESP32_USB_IDS = {(0x10C4, 0xEA60): "CP210x", (0x1A86, 0x7523): "CH340", (0x1A86, 0x55D4): "CH9102",
                 (0x0403, 0x6001): "FTDI"}


def find_esp32_port():
    """COM port of the first USB-serial chip used on ESP32 dev boards, or None."""
    from serial.tools import list_ports
    for p in list_ports.comports():
        if (p.vid, p.pid) in ESP32_USB_IDS:
            return p.device
    return None


class Esp32Link:
    """Line-based serial link. A reader thread turns incoming lines into state (bar present, E-STOP)
    and a heartbeat thread keeps the ESP32 link watchdog satisfied."""

    def __init__(self, port="auto", baud=115200, verbose=False):
        import serial
        if port == "auto":
            port = find_esp32_port()
            if port is None:
                raise RuntimeError("No ESP32 found on USB. Use a data (not charge-only) cable, install the "
                                   "CP210x/CH340 driver, or set esp32.serial_port in sorter_config.json (e.g. COM5).")
        self.port, self.verbose = port, verbose
        self.ser = serial.serial_for_url(port, baudrate=baud, timeout=0.1)
        self.wlock = threading.Lock()
        self.cond = threading.Condition()
        self.lines = []  # received lines not yet consumed by wait_for()
        self.bar = False
        self.estop = False
        self.on_estop, self.on_resume = [], []
        self.running = True
        threading.Thread(target=self._reader, daemon=True).start()
        # opening the port resets most DevKits: wait for READY, otherwise check it is already running
        if not self.wait_for(lambda ln: ln.startswith("READY"), timeout=3.0):
            if not self.request("PING", lambda ln: ln == "PONG", timeout=2.0):
                raise RuntimeError(f"ESP32 on {port} is not answering - is the soap-sorter firmware flashed?")
        threading.Thread(target=self._heartbeat, daemon=True).start()
        st = self.status()
        self.bar = st.get("bar") == "1"
        self.estop = st.get("mode") == "ESTOP"

    def _reader(self):
        buf = b""
        while self.running:
            try:
                chunk = self.ser.read(256)
            except Exception:  # noqa: BLE001 - cable pulled (or port closed on exit)
                if self.running:
                    print("ESP32 disconnected - check the USB cable")
                self.running = False
                break
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode(errors="replace").strip()
                if line:
                    self._handle(line)

    def _handle(self, line):
        if self.verbose:
            print(f"    [esp32] {line}")
        if line == "BAR 1":
            self.bar = True
        elif line == "BAR 0":
            self.bar = False
        elif line == "ESTOP":
            self.estop = True
            for cb in self.on_estop:
                cb()
        elif line == "RESUME":
            self.estop = False
            for cb in self.on_resume:
                cb()
        elif line in ("AUTO REJECT", "LINK LOST", "LINK OK") and not self.verbose:
            print(f"    [esp32] {line}")
        with self.cond:
            self.lines.append(line)
            del self.lines[:-200]
            self.cond.notify_all()

    def _heartbeat(self):
        while self.running:
            try:
                self.send("HB")
            except Exception:  # noqa: BLE001
                break
            time.sleep(0.5)

    def send(self, line):
        with self.wlock:
            self.ser.write((line + "\n").encode())

    def wait_for(self, pred, timeout=2.0):
        """Wait for a received line matching pred; consumes it and everything before it."""
        end = time.monotonic() + timeout
        with self.cond:
            idx = 0
            while True:
                for i in range(idx, len(self.lines)):
                    if pred(self.lines[i]):
                        line = self.lines[i]
                        del self.lines[: i + 1]
                        return line
                idx = len(self.lines)
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self.cond.wait(left)

    def request(self, line, pred, timeout=2.0):
        with self.cond:
            self.lines.clear()
        self.send(line)
        return self.wait_for(pred, timeout)

    def status(self):
        reply = self.request("STATUS", lambda ln: ln.startswith("STATUS"), 2.0) or ""
        return dict(kv.split("=", 1) for kv in reply.split()[1:] if "=" in kv)

    def configure(self, cfg):
        """Send the tray angles and options from sorter_config.json (the laptop file is the master copy)."""
        s, e = cfg["servo"], cfg["esp32"]
        for key, val in (("FLAT", s["flat"]), ("GOOD", s["good"]), ("REJECT", s["reject"]),
                         ("HOLD", s["hold_s"] * 1000), ("SPEED", s["speed_dps"]),
                         ("IRLOW", int(e["ir_active_low"])), ("TIMEOUT", e["decision_timeout_s"] * 1000)):
            r = self.request(f"SET {key} {val:g}", lambda ln: ln.startswith(("OK SET", "ERR")))
            if not r or r.startswith("ERR"):
                raise RuntimeError(f"ESP32 did not accept SET {key}: {r}")

    def close(self):
        self.running = False
        try:
            self.ser.close()
        except Exception:  # noqa: BLE001
            pass


class SerialServo(_ServoBase):
    """move_to() is for calibration; sort() runs the tilt-hold-return sequence on the ESP32."""

    def __init__(self, link, **kw):
        super().__init__(**kw)
        self.link = link

    def move_to(self, angle, smooth=True):
        r = self.link.request(f"ANGLE {angle:g}", lambda ln: ln.startswith(("OK ANGLE", "ERR")))
        if r is None or r.startswith("ERR"):
            print(f"    [esp32] ANGLE refused: {r}")
        else:
            self.angle = angle

    def sort(self, decision, check=None, timeout=10.0):
        word = "REJECT" if decision == "DEFECTIVE" else "GOOD"
        r = self.link.request(f"SORT {word}", lambda ln: ln.startswith(("ACK SORT", "ERR")))
        if r is None or r.startswith("ERR"):
            if check:
                check()  # refused because of E-STOP -> raise EStop rather than a generic error
            raise RuntimeError(f"ESP32 refused SORT {word}: {r}")
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if check:
                check()
            if self.link.wait_for(lambda ln: ln.startswith("DONE"), timeout=0.05):
                return
        raise RuntimeError("ESP32 did not finish the sort")

    def off(self):
        self.link.request("SERVO OFF", lambda ln: ln.startswith(("OK", "ERR")))
        self.angle = None


class SerialIO:
    """Same interface as PiIO. The single button is E-STOP (press) and RESUME (press again)."""

    def __init__(self, cfg, link):
        self.link = link
        self.start_evt, self.estop_evt = threading.Event(), threading.Event()
        link.on_estop.append(self.estop_evt.set)
        link.on_resume.append(self.start_evt.set)
        if link.estop:
            self.estop_evt.set()
        self._led = None

    def bar_present(self):
        return self.link.bar

    def leds(self, green=False, red=False, yellow=False):
        st = "R" if red else "Y" if yellow else "G" if green else "OFF"
        if st != self._led:
            self.link.send(f"LED {st}")
            self._led = st

    def blink(self, which, on_time=0.25):
        pass  # the ESP32 blinks by itself for E-STOP and link loss

    def beep(self, seconds=0.15, n=1):
        self.link.send(f"BEEP {n} {int(seconds * 1000)}")

    def close(self):
        try:
            self.leds()
        finally:
            self.link.close()


def make_hardware(cfg, sim=False, camera=None, verbose=False):
    """(io, servo) for the configured controller: 'esp32' (laptop + ESP32), 'pi', or simulation."""
    s = cfg["servo"]
    kw = dict(min_us=s["min_us"], max_us=s["max_us"], speed_dps=s["speed_dps"])
    if sim:
        return SimIO(cfg, camera), SimServo(**kw)
    if cfg["controller"] == "esp32":
        link = Esp32Link(cfg["esp32"]["serial_port"], verbose=verbose)
        print(f"ESP32 connected on {link.port}")
        link.configure(cfg)
        return SerialIO(cfg, link), SerialServo(link, **kw)
    return PiIO(cfg), make_servo(cfg)
