# Soap Sorter – Raspberry Pi 4 Setup (camera + servo only)

Pi 4 + Logitech C270 + MG996R servo. No IR sensor, LEDs, buttons or buzzer:
the camera watches the tray, and **as soon as the model detects a defective bar the servo swings to the
reject angle, holds, and returns to rest**. Good bars: the servo does nothing.

Script: `pi_sorter.py` (settings in `pi_sorter_config.json`, created on first run).
The older `sorter.py` (tilting tray with IR sensor / LEDs / ESP32) is kept but not used on this setup.

## 1. Parts

| Part | Why |
|---|---|
| Raspberry Pi 4 + official 5.1 V 3 A USB-C PSU | Cheap chargers cause undervoltage resets |
| microSD 32 GB+ with Raspberry Pi OS 64-bit | Already prepared (hostname `soap-sorter`, user `pi`) |
| Logitech C270 | Same camera as the training photos; use a blue USB 3 port |
| MG996R servo + metal horn | The reject arm / flap |
| 5–6 V, 3 A DC adapter + barrel-jack screw terminal | **Servo-only supply** – never power the servo from the Pi |
| 1000 µF 16 V capacitor | Across the servo supply; absorbs current spikes |
| 3 jumper wires | Signal + ground to the Pi |
| Rigid camera stand | Same height/angle as the training photos, pointing straight down at the tray |

## 2. Wiring (3 connections)

| MG996R wire | Goes to |
|---|---|
| orange (signal) | **GPIO18 / physical pin 12** |
| red (+) | servo adapter **+** (NOT the Pi) |
| brown (−) | servo adapter **−** **and** Pi **GND (pin 14)** |

Capacitor: + leg to servo +, − leg (stripe) to servo −.
The Pi GND and the servo adapter − **must** be connected, or the servo will jitter / not move.
Check the adapter's voltage and polarity with a multimeter before connecting the servo.

**Temporary bench test only (servo with nothing attached, no adapter):** with the Pi powered off, connect
orange → pin 12 (GPIO18), red → pin 2 (5 V), brown → pin 6 (GND). Never use a 3.3 V pin. Do not hold or block
the servo arm: a stalled MG996R draws enough current to reset the Pi. Use the separate adapter once the arm
carries any load.

## Live view on the laptop (no HDMI needed)

While `pi_sorter.py` runs, open **http://soap-sorter.local:8000** in a browser on the same Wi-Fi
(or `http://<pi-ip>:8000`). It shows the camera, GOOD / DEFECTIVE, P(defective) and the reject count.
Port is `web_port` in the settings. Start it from the laptop with:
`ssh -t pi@soap-sorter.local "cd ~/soap-sorter && .venv/bin/python -u pi_sorter.py"`

## 3. Pi software (already done)

- `dtoverlay=pwm,pin=18,func=2` and `dtparam=audio=off` in `/boot/firmware/config.txt` (hardware PWM on GPIO18)
- Project in `~/soap-sorter/`, Python venv in `~/soap-sorter/.venv`, model in `models/`

Connect from the laptop: `ssh pi@soap-sorter.local`, then `cd ~/soap-sorter`.

## 4. First run

1. **Servo angles** (before fitting the arm):
   ```bash
   .venv/bin/python pi_sorter.py --calibrate
   ```
   Type angles (or `+` / `-`) to move the servo. `r` saves the current angle as REST, `d` as REJECT,
   `t` tests a swing, `q` saves and quits.
2. **Test swing:** `.venv/bin/python pi_sorter.py --test-servo`
3. **Camera:** mount it over the tray at the training height, usual lighting.
4. **Run** with the tray **empty** at start-up:
   ```bash
   .venv/bin/python pi_sorter.py            # Ctrl+C to stop
   .venv/bin/python pi_sorter.py --threshold 0.43   # stricter: fewer false rejects
   ```

## 5. How it decides

- At start-up it takes a picture of the **empty tray**. The model only runs while the image differs from it
  (`presence_mad`), so an empty tray cannot trigger the servo. A hand or any other object in view can.
  **Important:** the model calls anything that isn't a soap bar on the leather "defective", so keep this
  check on, start with the tray empty, and keep the camera and lighting fixed while it runs. If the light
  changes a lot, restart the script to retake the empty picture.
- A bar is rejected when P(defective) ≥ `threshold` on `confirm_frames` frames in a row (default 0.30 × 2).
- After a rejection it waits `cooldown_s`, then until the tray is empty again (up to `clear_timeout_s`),
  so one bar is never rejected twice.
- Every rejection is logged to `logs/reject_log.csv`, with the frame saved in `logs/images/defective/`.

## 6. Settings (`pi_sorter_config.json`)

| Key | Default | Meaning |
|---|---|---|
| `threshold` | 0.30 | Reject if P(defective) ≥ this |
| `confirm_frames` | 2 | Consecutive defective frames before the servo moves (1 = fastest, more false triggers) |
| `presence_check` | true | Only classify when the tray differs from the empty picture |
| `presence_mad` | 8.0 | How different the image must be to count as "bar present" |
| `cooldown_s` | 1.0 | Minimum time between rejections |
| `clear_timeout_s` | 5.0 | Max wait for the tray to empty after a rejection |
| `camera_index` | 0 | `/dev/video0` = the C270 on the Pi |
| `servo.rest` / `servo.reject` | 90 / 150 | Set with `--calibrate` |
| `servo.hold_s` | 0.8 | How long the servo stays at the reject angle |
| `servo.speed_dps` | 360 | Swing speed in degrees/second |
| `servo.driver` | `hardware` | `gpiozero` = software PWM fallback (servo may twitch) |
