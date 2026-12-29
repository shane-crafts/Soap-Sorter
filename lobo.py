"""Leave-one-brand-out evaluation: for each brand, train on the other 13 and test on the held-out one.

    .venv\\Scripts\\python lobo.py                  # all 14 folds (resumes: finished folds are skipped)
    .venv\\Scripts\\python lobo.py --epochs 8 --brands dove rin

Per fold: other brands -> 85/15 train/val (stratified by brand+class, duplicate bursts kept together),
train YOLOv8n-cls with the same augmentation as train.py, tune the threshold on that val split,
then test on every image of the held-out brand. Results: outputs/lobo/<brand>.json + outputs/lobo_summary.md
"""
import argparse
import json
import shutil

import numpy as np

from audit_data import run_audit
from soaplib import (ROOT, OnnxSoapClassifier, binary_metrics, duplicate_groups, materialise,
                     stratified_split, tune_threshold)
from train import auc, export_onnx, score, train_model

OUT = ROOT / "outputs" / "lobo"


def run_fold(brand, items, groups, args):
    split_dir = ROOT / "datasets" / f"lobo_{brand}"
    rest = [i for i in items if i["brand"] != brand]
    splits = stratified_split(rest, groups, ratios=(0.85, 0.15, 0.0), seed=args.seed)
    splits["test"] = [i for i in items if i["brand"] == brand]
    manifest = materialise(splits, split_dir)

    best = train_model(split_dir, f"lobo_{brand}", args.epochs, args.imgsz, patience=args.epochs)
    clf = OnnxSoapClassifier(export_onnx(best, args.imgsz, split_dir / "model.onnx"))
    _, yv, pv = score(clf, manifest, "val")
    thr, _ = tune_threshold(yv, pv)
    _, yt, pt = score(clf, manifest, "test")
    res = {"brand": brand, "epochs": args.epochs, "imgsz": args.imgsz, "threshold": thr,
           "n_train": len(splits["train"]), "n_val": len(splits["val"]),
           "test": binary_metrics(yt, pt, thr), "test_at_0.5": binary_metrics(yt, pt, 0.5), "auc": auc(yt, pt)}
    (OUT / f"{brand}.json").write_text(json.dumps(res, indent=1))
    shutil.rmtree(split_dir, ignore_errors=True)  # copies only; keep disk usage down
    shutil.rmtree(ROOT / "runs" / f"lobo_{brand}", ignore_errors=True)
    return res


def summarise():
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    lines = ["| Held-out brand | n (good/def) | Accuracy | Defective recall | Defective precision | Good recall | AUC | Thr |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        t = r["test"]
        lines.append(f"| {r['brand']} | {t['tn'] + t['fp']}/{t['tp'] + t['fn']} | {t['accuracy']:.3f} | "
                     f"{t['recall_defective']:.3f} | {t['precision_defective']:.3f} | {t['recall_good']:.3f} | "
                     f"{r['auc']:.3f} | {r['threshold']:.2f} |")
    keys = ["accuracy", "recall_defective", "precision_defective", "recall_good"]
    mean = {k: np.mean([r["test"][k] for r in rows]) for k in keys}
    lines.append(f"| **mean ({len(rows)} folds)** | | **{mean['accuracy']:.3f}** | **{mean['recall_defective']:.3f}** | "
                 f"**{mean['precision_defective']:.3f}** | **{mean['recall_good']:.3f}** | "
                 f"**{np.mean([r['auc'] for r in rows]):.3f}** | |")
    md = "\n".join(lines)
    (ROOT / "outputs" / "lobo_summary.md").write_text(md + "\n")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--brands", nargs="*")
    ap.add_argument("--redo", action="store_true", help="re-run folds that already have results")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    items, rep = run_audit(verbose=False)
    groups = duplicate_groups(items, rep)
    for b in args.brands or sorted({i["brand"] for i in items}):
        if (OUT / f"{b}.json").exists() and not args.redo:
            print(f"[{b}] done already, skipping"); continue
        r = run_fold(b, items, groups, args)
        t = r["test"]
        print(f"[{b}] acc {t['accuracy']:.3f}  def-recall {t['recall_defective']:.3f}  "
              f"good-recall {t['recall_good']:.3f}  AUC {r['auc']:.3f}", flush=True)
    summarise()


if __name__ == "__main__":
    main()
