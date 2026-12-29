# Soap Sorter – Model Results

Binary classifier (**good vs defective**) for a Raspberry Pi + Logitech C270 sorting station.
One general model across all 14 brands, YOLOv8n-cls (Ultralytics 8.4, ImageNet-pretrained, fine-tuned).

## 1. Dataset

883 images, all 1280×720 from the C270, 14 brands × {good, defective}. Every brand has both classes.

| Brand | Good | Defective | | Brand | Good | Defective |
|---|---|---|---|---|---|---|
| brandA | 31 | 36 | | fiama | 30 | 32 |
| brandB | 30 | 41 | | hamam | 30 | 29 |
| brandC | 29 | 42 | | lifeboy | 30 | 32 |
| brandD | 30 | 40 | | mysore | 29 | 31 |
| brandE | 31 | 34 | | patanjali | 22 | 20 |
| dettol | 31 | 39 | | rin | 32 | 31 |
| dove | 31 | 32 | | vim | 29 | 29 |
| | | | | **Total** | **415** | **468** |

**Data checks** (`audit_data.py`, report in `outputs/audit.json`):
- No corrupt files, no missing or unexpected brands, no exact (byte-identical) duplicates.
- **282 near-duplicate pairs**: burst frames of the same bar, always within the same brand and class.
  Each burst is kept in a single split so near-copies can't leak from train into test.
- Perceptual hashing (pHash) was tried first and rejected. The shared leather background dominates every
  frame, so pHash "matched" different brands and labels. A pixel-difference test on thumbnails
  (mean |Δ| < 2/255) separates true bursts cleanly: 0 matches across brands or labels.
- patanjali is the smallest brand (42 images).
- brandA is Savlon and brandB is Lux. Lux defects are small chips on an otherwise identical bar, which makes it the hardest brand.
- In ~23% of frames the soap is off-centre. Ultralytics' default square centre-crop would cut part of the bar off,
  so every frame is **letterboxed** (black padding to a square) instead. Training, evaluation and
  `predict.py` all use the same preprocessing.

Originals in `./data` were only read. Split copies (letterboxed PNGs) are in `datasets/soap_split/`,
with `manifest.json` mapping every copy back to its source file.

## 2. Training setup

| Item | Value |
|---|---|
| Model | YOLOv8n-cls, 1.44 M params, transfer learning from ImageNet |
| Input | 320×320 RGB, full frame letterboxed |
| Split | 70 / 15 / 15 stratified by brand × class → 595 / 145 / 143 |
| Augmentation | rotation ±180°, H+V flips, ±5% shift, 0.9–1.15 zoom, brightness/contrast ±35%, saturation ±25%, Gaussian blur (p=0.3) |
| Not used | random-resized crops and random erasing (they can remove the defect and create mislabelled samples) |
| Training | 40 epochs max, patience 15 (early-stopped at epoch 33), batch 32, CPU (Ryzen 5 7535HS), ~20 min |
| Decision rule | DEFECTIVE if P(defective) ≥ **0.43** |
| Threshold tuning | on the validation set, maximising F2 for the defective class (recall weighted 2×) |

Note on the threshold: the model separated the validation set perfectly (100%), so every threshold
from 0.23 to 0.63 scored equally well (the highest-scoring good image was at P=0.22, the lowest-scoring defective at 0.63).
0.43 is the middle of that range. Lowering it to 0.3 (`--threshold 0.3` in `predict.py`) would have caught the one
missed Lux bar (P=0.35) with no new false alarms on this test set (highest good image: P=0.06), while staying
above every good image in validation. Try it on live data before relying on it.

## 3. Test-set results (143 held-out images)

All numbers come from the exported **ONNX** model run on the original image files, using the same code as `predict.py`.

| Metric | Value |
|---|---|
| **Accuracy** | **99.3 %** (142 / 143) |
| Defective recall | 98.7 % (76 / 77) |
| Defective precision | 100 % (0 false alarms) |
| Good recall | 100 % (66 / 66) |
| Good precision | 98.5 % |
| ROC AUC | 1.000 |

Confusion matrix: `outputs/confusion_test.png`

|  | Pred defective | Pred good |
|---|---|---|
| **True defective** | 76 | 1 |
| **True good** | 0 | 66 |

The only error is `brandB_defective_0010.png` (Lux, small chip), with P(defective) = 0.35.

**Per-brand test breakdown**

| Brand | n (good/def) | Accuracy | Defective recall |
|---|---|---|---|
| brandA | 5/5 | 1.00 | 1.00 |
| brandB | 4/6 | 0.90 | 0.83 |
| brandC | 5/6 | 1.00 | 1.00 |
| brandD | 4/6 | 1.00 | 1.00 |
| brandE | 5/5 | 1.00 | 1.00 |
| dettol | 6/6 | 1.00 | 1.00 |
| dove | 5/6 | 1.00 | 1.00 |
| fiama | 4/6 | 1.00 | 1.00 |
| hamam | 4/5 | 1.00 | 1.00 |
| lifeboy | 4/6 | 1.00 | 1.00 |
| mysore | 6/5 | 1.00 | 1.00 |
| patanjali | 4/4 | 1.00 | 1.00 |
| rin | 6/6 | 1.00 | 1.00 |
| vim | 4/5 | 1.00 | 1.00 |

Caveat: the test set is small (8–12 images per brand), so a single error moves a brand's score by about 10 points.
Results this high usually mean the test images closely resemble the training images (same camera, background and
lighting, and often the same physical bar photographed several times). The leave-one-brand-out results below are
the harder test.

## 4. Leave-one-brand-out (generalisation to an unseen brand)

For each brand, a fresh model was trained on the other 13 brands (85/15 train/val, 12 epochs, same
augmentation), the threshold was tuned on that validation split, and the model was tested on **all** images of the held-out brand.
(`lobo.py`, per-brand JSON in `outputs/lobo/`, table in `outputs/lobo_summary.md`)

| Held-out brand | n (good/def) | Accuracy | Defective recall | Defective precision | Good recall | AUC | Thr |
|---|---|---|---|---|---|---|---|
| brandA | 31/36 | 0.881 | 1.000 | 0.818 | 0.742 | 1.000 | 0.09 |
| brandB | 30/41 | 0.577 | 1.000 | 0.577 | 0.000 | 0.937 | 0.27 |
| brandC | 29/42 | 0.606 | 1.000 | 0.600 | 0.034 | 1.000 | 0.38 |
| brandD | 30/40 | 0.700 | 0.875 | 0.686 | 0.467 | 0.869 | 0.33 |
| brandE | 31/34 | 0.738 | 0.794 | 0.730 | 0.677 | 0.824 | 0.40 |
| dettol | 31/39 | 0.443 | 0.000 | 0.000 | 1.000 | 0.915 | 0.39 |
| dove | 31/32 | 0.635 | 0.562 | 0.667 | 0.710 | 0.713 | 0.43 |
| fiama | 30/32 | 0.484 | 0.594 | 0.500 | 0.367 | 0.545 | 0.28 |
| hamam | 30/29 | 0.915 | 0.828 | 1.000 | 1.000 | 0.998 | 0.56 |
| lifeboy | 30/32 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.48 |
| mysore | 29/31 | 0.783 | 1.000 | 0.705 | 0.552 | 0.992 | 0.39 |
| patanjali | 22/20 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.40 |
| rin | 32/31 | 0.762 | 1.000 | 0.674 | 0.531 | 1.000 | 0.54 |
| vim | 29/29 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.36 |
| **mean of 14** | | **0.752** | **0.832** | **0.711** | **0.649** | **0.914** | |

Pooled over all 883 held-out images: accuracy 73.8%, defective recall 82.3% (83 of 468 defective bars missed),
good recall 64.3%. Median AUC 0.995.

**Interpretation**

- **On a brand it has never seen, the model is much weaker:** 75% mean accuracy versus 99% on known brands.
  The 99% test result depends on every brand being in the training data.
- **Results vary widely by brand.** Three brands (lifeboy, patanjali, vim) transfer perfectly. Fiama is close to
  chance (AUC 0.55) and dove is weak (0.71).
- **Most failures are a threshold shift, not a failure to see damage.** 8 of 14 brands have AUC ≥ 0.95, so the
  model still ranks that brand's defective bars above its good ones, but the whole brand's scores are shifted
  relative to a threshold tuned on the other brands. brandC (AUC 1.000, but 28 of 29 good bars rejected) is the clearest example.
- **The shift goes either way.** Most brands shift towards "defective" (good bars rejected; brandB, brandC,
  mysore, rin). **Dettol shifts towards "good": every one of its 39 defective bars was passed as good.**
  So on an unseen brand the model is not reliably fail-safe.
- **Practical rule:** every brand the sorter handles must be in the training set. For a new brand, collect ~30 good and
  ~30 defective images and retrain (`train.py`, ~20 min on this laptop). For brands with high AUC, retuning the
  threshold on a few labelled bars might be enough, but you can't tell which brands those are without labelled data.
- Side note: when the validation split is perfectly separated, the tuned threshold can land far from 0.5
  (e.g. 0.09 for brandA, which scores 100% at 0.5). Only a few folds are affected, and the overall conclusion holds at either threshold.

## 5. Where the model looks (Grad-CAM)

`outputs/gradcam/gradcam_overview.png` (individual images: `outputs/gradcam/*_cam.png`).
Grad-CAM on the last feature map, explaining the predicted class.

- **Defective bars:** the heat sits on the damage itself: the crack across the mysore and fiama bars, the
  broken end of patanjali, the chipped corner of brandD.
- **Good bars:** the heat sits on the bar body and its edges. On no image did the background or the
  letterbox padding carry the decision, so the model isn't using a background shortcut.
- **The missed Lux bar:** attention is spread over the lower edge with no strong focus, which fits its
  borderline score (0.35).

## 6. Deployment files (`models/`)

| File | Size | Notes |
|---|---|---|
| `soap_cls.onnx` | 5.8 MB | Main model. ~30 ms/image on the laptop CPU with onnxruntime |
| `soap_cls.tflite` | 5.8 MB | float32. Max difference vs ONNX 6e-7, 0/143 decisions changed |
| `soap_cls_fp16.tflite` | 2.9 MB | float16 weights. Max ΔP 0.002, 0/143 decisions changed |
| `soap_cls.json` | – | imgsz, letterbox size, class order, tuned threshold (read by `predict.py`) |
| `soap_cls.pt` | 3.0 MB | PyTorch weights (for Grad-CAM / retraining) |

TFLite was produced with onnx2tf from the ONNX file (`export_tflite.py`, in its own `.venv-tflite`).

## 7. How to rerun

```powershell
.venv\Scripts\python audit_data.py                    # data checks only
.venv\Scripts\python train.py                         # split + train + threshold + test + ONNX export
.venv\Scripts\python lobo.py --epochs 12              # leave-one-brand-out (resumable, ~2 h)
.venv\Scripts\python lobo_status.py --watch           # progress of a running lobo.py
.venv\Scripts\python gradcam.py                       # heatmaps
.venv-tflite\Scripts\python export_tflite.py          # ONNX -> TFLite
.venv\Scripts\python predict.py path\to\img_or_folder [--csv out.csv] [--threshold 0.3]
```

On the Pi: copy `predict.py`, `models/soap_cls.onnx` and `models/soap_cls.json`, then
`pip install -r requirements-pi.txt` (numpy, pillow, onnxruntime). `SoapClassifier.classify(frame)` takes a PIL
image or an RGB numpy array straight from the camera.

## 8. Limitations

- **The model does not generalise reliably to unseen brands** (Section 4: 75% mean accuracy, and one brand had
  every defective bar passed). Only sort brands that were in the training data.
- All data comes from one setup (one background, one lighting rig). Expect lower accuracy if the background,
  lighting or camera height changes. Re-collect a few images at the final station and re-check.
- ~30 images per class per brand, often several shots of the same bar. The test set is small, so the
  99% figure has wide error bars.
- The hardest case is small chips (Lux/brandB). For a stricter sorter, lower the threshold and accept some
  false rejects.
- Environment: Python 3.12.10 (3.10/3.11 were not installed). CPU PyTorch was used because the drive had
  too little free space for the CUDA build.
