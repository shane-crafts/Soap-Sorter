# Soap Sorter

A vision-based quality sorter for bars of soap. A Logitech C270 camera looks down at a bar, a small neural network decides whether it is **good** or **defective**, and a servo pushes defective bars aside.

- **Model:** YOLOv8n-cls (1.44 M parameters), fine-tuned from ImageNet and exported to ONNX / TFLite
- **Deployment:** Raspberry Pi 4 running `pi_sorter.py` (camera + model + one servo, with a live browser view)
- **Data:** 883 photos, 14 soap brands, good vs defective (included in `data/`)

## Results

| Test | Result |
|---|---|
| Held-out test set (143 images, brands seen in training) | **99.3 %** accuracy (142/143), defective recall 98.7 %, 0 false alarms, ROC AUC 1.000 |
| Leave-one-brand-out (14 models, each tested on a brand it never saw) | **75.2 %** mean accuracy, defective recall 83.2 %, median AUC 0.995 |
| ONNX → TFLite parity | max ΔP 6e-7 (fp32) / 0.002 (fp16), 0/143 decisions changed |
| Inference speed | ~30 ms/image on a laptop CPU, ~256 ms/image on the Pi 4 |

So the model is reliable on the brands it was trained on, and much weaker on brands it hasn't seen. The details, including the per-brand breakdown, the Grad-CAM analysis and the limitations, are in **[RESULTS.md](RESULTS.md)**. Graphs are in [`report/figures/`](report/figures) and score tables in [`report/scores/SCORES.md`](report/scores/SCORES.md).

## Method in brief

1. **Audit** (`audit_data.py`): checks for corrupt files, missing classes and duplicates. It found 282 near-duplicate burst pairs using a thumbnail pixel-difference test. Perceptual hashing was rejected because the shared background made different brands match.
2. **Split** 70/15/15, stratified by brand × class. Duplicate bursts are kept in one split (union-find) so near-copies cannot leak from training into test.
3. **Letterbox** every frame to a square instead of centre-cropping it, because about 23 % of bars are off-centre.
4. **Train** with rotation, flip, shift, zoom, colour and blur augmentation. Random crops and random erasing are deliberately left out, because they can remove the defect while the label still says defective.
5. **Threshold** tuned on the validation set using F2 for the defective class (a missed defect costs more than a false reject).
6. **Validate honestly** with a leave-one-brand-out test (`lobo.py`) and Grad-CAM heatmaps (`gradcam.py`), which confirm the model looks at the damage and not the background.

## Repository layout

| Path | What it is |
|---|---|
| `data/good/<brand>_good/`, `data/defective/<brand>_defective/` | The 883 original photos (1280×720). The folder name is the label |
| `soaplib.py` | Shared helpers: dataset indexing, audit, split, letterbox, ONNX inference, metrics |
| `audit_data.py`, `train.py`, `lobo.py`, `lobo_status.py`, `gradcam.py`, `make_report.py`, `export_tflite.py` | Training and evaluation pipeline (laptop) |
| `predict.py` | Standalone classifier (numpy + pillow + onnxruntime only). Runs on the Pi too |
| `pi_sorter.py`, `hardware.py` | **Current deployment:** Raspberry Pi 4 sorter with live MJPEG view on port 8000 |
| `live_test.py` | Laptop webcam test with live predictions; saves labelled frames for retraining |
| `sorter.py`, `esp32_link.py`, `servo_calibrate.py`, `firmware/` | Earlier design: laptop does the vision, an ESP32 drives a tilting tray (PlatformIO firmware with serial protocol, E-STOP and watchdog) |
| `wifi_connect.sh` | Keeps the headless Pi connected to a saved Wi-Fi network |
| `models/` | Trained model: `soap_cls.onnx` (main), TFLite fp32/fp16, PyTorch weights, `soap_cls.json` metadata |
| `outputs/`, `runs/final/`, `report/` | Audit report, test results, training logs/curves, Grad-CAM images, all report figures and score tables |
| `RESULTS.md`, `PI_SETUP.md`, `ESP32_SETUP.md` | Results write-up and hardware setup guides |

## Quick start

```powershell
# Python 3.12, CPU-only PyTorch
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Classify images with the trained model
.venv\Scripts\python predict.py data\defective\brandA_defective
.venv\Scripts\python predict.py some_image.jpg --threshold 0.3

# Reproduce training and evaluation
.venv\Scripts\python train.py          # audit + split + train + threshold + test + ONNX export (~20 min CPU)
.venv\Scripts\python lobo.py           # leave-one-brand-out (~2 h)
.venv\Scripts\python gradcam.py        # heatmaps
.venv\Scripts\python make_report.py    # figures and score tables
```

On the Raspberry Pi, see [PI_SETUP.md](PI_SETUP.md):

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements-pi.txt
.venv/bin/python pi_sorter.py              # run (start with the tray empty)
.venv/bin/python pi_sorter.py --view-only  # live labels, servo never moves
.venv/bin/python pi_sorter.py --calibrate  # set servo rest / reject angles
```

## Project status

- ✅ Model trained, evaluated and exported. It runs on the Pi at about 256 ms per frame
- ✅ Live detection on the Pi, with rejection decisions logged from real bars, and the live browser view working
- ⚠️ **The reject servo has not moved yet.** The Pi produces correct PWM pulses, verified at 30°, 90° and 150°, and the same servos also failed on an ESP32, so the fault is on the servo or power side. The next step is measuring the voltage at the servo plug, or trying a new servo.

## Known limitations

- Only trained brands are reliable. On unseen brands accuracy dropped to 75 %, and on one brand every defective bar was passed.
- All photos come from one camera, background and lighting setup. A different station needs new photos and a re-check.
- The empty-tray check only detects that something changed. A hand in view can trigger a rejection.
- The test set is small (143 images), so the 99.3 % figure has wide error bars.
