"""Train the good-vs-defective soap classifier (YOLOv8n-cls), tune the threshold, evaluate, export.

    .venv\\Scripts\\python train.py                 # full run
    .venv\\Scripts\\python train.py --epochs 10     # quick run
    .venv\\Scripts\\python train.py --tflite        # also try a TFLite export

Steps: audit ./data (read-only) -> 70/15/15 split by brand+class into datasets/soap_split (copies)
-> fine-tune -> export ONNX -> tune P(defective) threshold on val -> report on test -> models/.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torchvision.transforms as T
from ultralytics import YOLO
from ultralytics.data import ClassificationDataset
from ultralytics.models.yolo.classify import ClassificationTrainer

from audit_data import run_audit
from soaplib import (ROOT, OnnxSoapClassifier, binary_metrics, duplicate_groups, materialise,
                     plot_confusion, stratified_split, tune_threshold)

SPLIT_DIR = ROOT / "datasets" / "soap_split"
MODELS = ROOT / "models"
OUT = ROOT / "outputs"


def soap_augment(size):
    """Augmentation for a top-down camera over a stopped bar: any rotation, flips, slight zoom/shift,
    lighting changes and mild blur. No random crops/erasing - they can cut off the defect itself."""
    return T.Compose([
        T.RandomAffine(degrees=180, translate=(0.05, 0.05), scale=(0.9, 1.15), fill=0),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.5),
        T.Resize((size, size)),
        T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.02),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
        T.ToTensor(),  # Ultralytics classify models expect 0-1 RGB, no mean/std normalisation
    ])


class SoapTrainer(ClassificationTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            ds.torch_transforms = soap_augment(self.args.imgsz)
        return ds


def train_model(split_dir, name, epochs, imgsz, batch=32, patience=15, seed=0):
    model = YOLO("yolov8n-cls.pt")  # ImageNet-pretrained -> transfer learning
    model.train(trainer=SoapTrainer, data=str(split_dir), epochs=epochs, imgsz=imgsz, batch=batch,
                patience=patience, seed=seed, deterministic=True, workers=4, device="cpu",
                project=str(ROOT / "runs"), name=name, exist_ok=True, plots=True, verbose=False)
    return Path(model.trainer.best)


def export_onnx(best_pt, imgsz, dst):
    onnx = Path(YOLO(str(best_pt)).export(format="onnx", imgsz=imgsz, simplify=True, opset=12, dynamic=False))
    shutil.copy2(onnx, dst)
    return Path(dst)


def score(clf, manifest, split):
    rows = [m for m in manifest if m["split"] == split]
    p = clf.p_defective([ROOT / m["src"] for m in rows])  # original frames, same preprocessing as predict.py
    y = np.array([m["cls"] == "defective" for m in rows])
    return rows, y, p


def per_brand(rows, y, p, thr):
    out = {}
    for b in sorted({r["brand"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["brand"] == b]
        out[b] = binary_metrics(y[idx], p[idx], thr)
    return out


def auc(y, p):
    pos, neg = p[y], p[~y]
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42, help="split seed")
    ap.add_argument("--tflite", action="store_true", help="also attempt a TFLite export (needs tensorflow)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)

    items, rep = run_audit()
    if rep["brands_missing_good"] or rep["brands_missing_defective"]:
        raise SystemExit("Some brands lack a good or defective folder - see above.")
    bad = {c.split(": ")[0] for c in rep["corrupt"]}
    items = [i for i in items if str(i["path"]) not in bad]

    splits = stratified_split(items, duplicate_groups(items, rep), seed=args.seed)
    manifest = materialise(splits, SPLIT_DIR)
    print({k: len(v) for k, v in splits.items()}, "->", SPLIT_DIR)

    best = train_model(SPLIT_DIR, "final", args.epochs, args.imgsz, args.batch)
    shutil.copy2(best, MODELS / "soap_cls.pt")
    clf = OnnxSoapClassifier(export_onnx(best, args.imgsz, MODELS / "soap_cls.onnx"))

    _, yv, pv = score(clf, manifest, "val")
    thr, fb = tune_threshold(yv, pv)
    rows, yt, pt = score(clf, manifest, "test")
    res = {
        "imgsz": args.imgsz, "epochs": args.epochs, "threshold": thr, "val_f2_defective": fb,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "val": binary_metrics(yv, pv, thr),
        "test": binary_metrics(yt, pt, thr), "test_at_0.5": binary_metrics(yt, pt, 0.5),
        "test_auc": auc(yt, pt), "test_per_brand": per_brand(rows, yt, pt, thr),
        "test_errors": [{"src": r["src"], "true": r["cls"], "p_defective": round(float(q), 4)}
                        for r, q, t in zip(rows, pt, yt) if (q >= thr) != t],
    }
    plot_confusion(res["test"], OUT / "confusion_test.png",
                   f"Test set (n={len(yt)}), threshold P(def)>={thr:.2f}")
    (OUT / "test_results.json").write_text(json.dumps(res, indent=1))
    (MODELS / "soap_cls.json").write_text(json.dumps({
        "classes": ["defective", "good"], "imgsz": args.imgsz, "letterbox_size": 640,
        "threshold_p_defective": thr, "input": "RGB float32 0-1, NCHW, letterboxed (black pad) to square"}, indent=1))

    t = res["test"]
    print(f"\nthreshold (tuned on val, F2 for defective): {thr:.2f}")
    print(f"TEST  acc {t['accuracy']:.3f} | defective P {t['precision_defective']:.3f} R {t['recall_defective']:.3f}"
          f" | good P {t['precision_good']:.3f} R {t['recall_good']:.3f} | AUC {res['test_auc']:.3f}")
    print(f"      TP {t['tp']} FN {t['fn']} FP {t['fp']} TN {t['tn']}")
    for b, m in res["test_per_brand"].items():
        print(f"  {b:<10} n={m['n']:>2} acc {m['accuracy']:.2f} def-recall {m['recall_defective']:.2f}")

    if args.tflite:
        try:
            tfl = YOLO(str(best)).export(format="tflite", imgsz=args.imgsz)
            shutil.copy2(tfl, MODELS / "soap_cls.tflite")
            print("TFLite export OK ->", MODELS / "soap_cls.tflite")
        except Exception as e:  # noqa: BLE001
            print("TFLite export failed:", e)


if __name__ == "__main__":
    main()
