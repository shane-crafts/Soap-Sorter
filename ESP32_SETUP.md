# Soap Sorter – Laptop + ESP32 setup

The laptop runs the camera and the model and decides GOOD / REJECT. The ESP32 DevKit V1 moves the tray,
reads the IR sensor and the button, and handles the safety stops by itself. They talk over the USB cable.

```
 C270 ──USB──► LAPTOP (sorter.py: camera, model, decision, live window, log)
                  │  USB serial 115200: "BAR 1" ▲   ▼ "SORT GOOD" / "SORT REJECT"
                  ▼
              ESP32 DevKit V1 ──► servo (tray)     ◄── IR sensor (bar on tray?)
                              ──► buzzer, LEDs     ◄── button (E-STOP / RESUME)
```

## 1. Parts

### You already have
| Part | Notes |
|---|---|
| ESP32 DevKit V1 | Controller |
| IR sensor (ST0050) | Detects a bar on the tray. See the note below |
| Buzzer | Active or passive. Test it as described below |
| 4-pin tactile button | E-STOP / RESUME |
| Servo | MG996R recommended. An SG90 only works with a very light tray |
| Laptop + Logitech C270 | Vision and decision |

### You still need
| Part | Qty | Why |
|---|---|---|
| **5 V 2–3 A power supply for the servo** | 1 | **Required.** A servo pulls 0.5–2 A spikes that reset the ESP32 or the laptop's USB port. A phone charger (5 V 2 A+) with a USB breakout board, or a 5 V adapter with a barrel-jack-to-screw-terminal adapter, both work |
| **470–1000 µF capacitor, ≥ 10 V** | 1 | Across the servo supply, smooths the current spikes |
| **Micro-USB *data* cable** | 1 | Charge-only cables don't show a COM port |
| Breadboard + jumper wires (M-M, M-F, F-F) | 1 set | The DevKit V1 is wide: use two half breadboards side by side, or F-F jumpers |
| Laptop charger, 2 free USB ports (or a hub) | – | Keep the laptop plugged in during the demo |

### Optional
| Part | Why |
|---|---|
| Green, red and yellow LEDs + 3 × 220 Ω | Status lights on the rig (the laptop window already shows the result) |
| NPN transistor (2N2222 / BC547) + 1 kΩ | Only if the buzzer draws more than ~20 mA, or you want it louder |
| Mechanical parts for the tray | As in `PI_SETUP.md` §1: 34 × 20 cm tray with the leather on top, pivot rod, servo bracket, camera stand, 2 bins |

### About your parts
- **IR sensor "ST0050":** I don't know this exact part number. The firmware assumes the common
  3-pin IR obstacle module: **VCC, GND, OUT**, where OUT goes **LOW** when something is in front of it.
  Check the pin labels on your board. If yours goes HIGH instead, change one setting (§5, step 3).
  - **Power it from 3V3, not 5 V.** Its OUT pin then can't exceed 3.3 V, which the ESP32 needs.
  - **Aim it sideways across the tray at bar height** (~1 cm above the leather), not down at the leather. Use the little
    potentiometer on the module to set the range so it sees a bar but not the far edge of the tray.
  - Reflective IR sensors can miss **dark** objects. Test it with the darkest bars you have.
    If it's unreliable, you can skip the sensor entirely: set `"presence": "camera"` in
    `sorter_config.json`, and the laptop detects bars by comparing with an empty-tray image.
- **Buzzer:** connect it briefly between 3V3 and GND. If it **beeps by itself**, it's *active* (the default).
  If it only **clicks**, it's *passive*: set `BUZZER_PASSIVE 1` in `firmware/include/config.h`
  (that variant compiles but hasn't been tested on hardware).
- **4-pin tactile button:** the pins are joined in pairs. Use two **diagonally opposite** legs and it
  will always work, whichever way round it sits.
- **Servo:** check that the tray tilts without strain. An SG90 (≈1.8 kg·cm) only manages a light,
  balanced tray (foam board or thin card). An MG996R (≈10 kg·cm) handles plywood or MDF easily.

## 2. Wiring

| From | To (ESP32 DevKit V1) |
|---|---|
| Servo signal (orange/yellow) | **D13** |
| Servo + (red) | **External 5 V supply +** (NOT the ESP32) |
| Servo − (brown/black) | External 5 V supply − **and** ESP32 **GND** |
| Capacitor | + leg to 5 V +, − leg (stripe) to 5 V − |
| IR sensor VCC / GND / OUT | **3V3** / GND / **D27** |
| Button | one leg to **D25**, diagonal leg to **GND** (no resistor: internal pull-up) |
| Buzzer + / − | **D19** / GND (long leg is usually +) |
| *(optional)* LEDs via 220 Ω | green D16, red D17, yellow D4, then set the pins in `config.h` |
| ESP32 USB | Laptop |

**Rules:**
- **Common ground:** the servo supply's − must connect to an ESP32 GND pin. Without it the servo jitters or ignores commands.
- Don't power the servo from the ESP32's VIN or 3V3 pins.
- Don't use D0, D2, D12, D15 (boot pins) or D34–D39 (input-only) for anything else.

## 3. Flash the firmware (PlatformIO)

Either:
- **VS Code:** install the *PlatformIO IDE* extension → *Open Folder* `D:\soap-sorter\firmware` →
  click the ✓ (Build), then → (Upload).
- **Command line** (already installed in this project's venv):
  ```powershell
  cd D:\soap-sorter\firmware
  $env:PLATFORMIO_CORE_DIR='D:\soap-sorter\.platformio'
  ..\.venv\Scripts\pio run -t upload          # build + flash (finds the COM port itself)
  ..\.venv\Scripts\pio device monitor         # talk to it by hand; Ctrl+C to exit
  ```

If upload says *"Failed to connect"*: hold the **BOOT** button on the DevKit when "Connecting…" appears.
If no COM port shows up at all, install the USB driver for the chip next to the USB socket:
**CP2102** (Silicon Labs CP210x driver) or **CH340** (WCH CH340 driver).

## 4. Talk to it by hand (protocol check)

In `pio device monitor`, the board prints `READY soap-sorter-fw 1.0`. Type these and press Enter:

| Type | Expect |
|---|---|
| `PING` | `PONG` |
| `STATUS` | `STATUS mode=IDLE bar=0 ir_raw=1 ...` |
| `ANGLE 60` | servo moves to 60°, `OK ANGLE 60` |
| `SORT GOOD` | tray tilts to GOOD and back: `ACK SORT GOOD` … `DONE GOOD` |
| `BEEP 2` | two beeps |
| *(hand in front of the IR sensor)* | `BAR 1`, then `BAR 0` when removed |
| *(press the button)* | `ESTOP` (servo goes limp). Press again: `RESUME` |

After 2 s without typing you'll see `LINK LOST`. That's the watchdog, and it's normal here.
The laptop software sends a heartbeat twice a second.

## 5. Calibrate, then run

```powershell
cd D:\soap-sorter
.\.venv\Scripts\python servo_calibrate.py
```
1. It connects to the ESP32 and moves the servo to 90°. **Fit the horn and tray now**, with the tray level.
2. `cam`: should say **1280x720**. If not, change `camera_index` in `sorter_config.json` (0 or 1).
3. `beam`: put a bar in front of the sensor. If it shows *BAR PRESENT* when nothing is there, set
   `"ir_active_low": 0` under `"esp32"` in `sorter_config.json`.
4. `buttons`: press the button twice. You should see E-STOP, then RESUME.
5. Type angles (`55`, `+`, `-`) until a bar slides into the GOOD bin, then `g`. Same for REJECT with `r`, and `f` for level.
   `t` tests the cycle, `q` saves.

```powershell
.\.venv\Scripts\python sorter.py              # live window opens; q in the window or Ctrl+C to stop
.\.venv\Scripts\python sorter.py --verbose    # also print every ESP32 message (for debugging)
```

## 6. What happens, and the safety rules

| Event | Behaviour |
|---|---|
| Bar placed | ESP32 sends `BAR 1` → laptop waits until the image is still → classifies 3 frames |
| Decision | `SORT GOOD` / `SORT REJECT` → ESP32 tilts, holds 0.7 s, returns flat, sends `DONE` |
| Button pressed | **E-STOP**: ESP32 releases the servo immediately and refuses movement until the button is pressed again |
| Laptop crashes / cable pulled | After 2 s: `LINK LOST`, tray goes flat, on-board LED blinks, bars are ignored |
| Laptop alive but no decision within 6 s | ESP32 sends the bar to **REJECT** by itself (`AUTO REJECT`) |
| Camera/model error, bar never stops moving | Laptop sends REJECT |

On-board blue LED: on = bar being checked or rejected · slow blink = no laptop · fast blink = E-STOP.

Settings live in `sorter_config.json` on the laptop and are sent to the ESP32 each time `sorter.py` starts:
`threshold` (default 0.30), `servo.flat/good/reject`, `servo.hold_s`, `servo.speed_dps`,
`esp32.serial_port` (`auto` or e.g. `COM5`), `esp32.ir_active_low`, `esp32.decision_timeout_s`, `presence`.

## 7. Test without hardware

```powershell
.\.venv\Scripts\python sorter.py --sim --images data\good\dove_good data\defective\mysore_defective --max-bars 6
.\.venv\Scripts\python servo_calibrate.py --sim
```
