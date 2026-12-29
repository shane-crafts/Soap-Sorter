"""Classify soap images as GOOD / DEFECTIVE with the exported model (no PyTorch needed).

    .venv\\Scripts\\python predict.py path\\to\\image.jpg
    .venv\\Scripts\\python predict.py path\\to\\folder --csv out.csv
    .venv\\Scripts\\python predict.py img.jpg --model models\\soap_cls.tflite
    .venv\\Scripts\\python predict.py img.jpg --threshold 0.3

Needs only numpy, pillow and onnxruntime (or tflite-runtime / ai-edge-litert for .tflite), so the
same file runs on the Raspberry Pi. Preprocessing mirrors training: letterbox the whole frame to a
square with black padding -> 640 -> imgsz, RGB 0-1.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASSES = ["defective", "good"]


def letterbox(im, size):
    im = im.convert("RGB")
    w, h = im.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(im, ((side - w) // 2, (side - h) // 2))
    return canvas.resize((size, size), Image.BILINEAR)


class SoapClassifier:
    def __init__(self, model_path, meta_path=None):
        model_path = Path(model_path)
        meta_path = Path(meta_path) if meta_path else model_path.with_suffix(".json")
        if not meta_path.exists():
            meta_path = model_path.parent / "soap_cls.json"
        self.meta = json.loads(meta_path.read_text())
        self.imgsz, self.lb = self.meta["imgsz"], self.meta["letterbox_size"]
        self.threshold = self.meta["threshold_p_defective"]
        self.tflite = model_path.suffix == ".tflite"
        if self.tflite:
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError:
                try:
                    from tflite_runtime.interpreter import Interpreter
                except ImportError:
                    from tensorflow.lite.python.interpreter import Interpreter
            self.interp = Interpreter(model_path=str(model_path))
            self.interp.allocate_tensors()
            self.inp = self.interp.get_input_details()[0]
            self.out = self.interp.get_output_details()[0]
        else:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            self.inp_name = self.sess.get_inputs()[0].name

    def preprocess(self, im):
        im = letterbox(im, self.lb).resize((self.imgsz, self.imgsz), Image.BILINEAR)
        x = np.asarray(im, dtype=np.float32)[None] / 255.0  # NHWC
        if self.tflite and self.inp["shape"][-1] == 3:
            return x
        return x.transpose(0, 3, 1, 2)  # NCHW

    def p_defective(self, im):
        """im: PIL image, numpy RGB array or path. Returns P(defective)."""
        if isinstance(im, (str, Path)):
            im = Image.open(im)
        elif isinstance(im, np.ndarray):
            im = Image.fromarray(im)
        x = self.preprocess(im)
        if self.tflite:
            self.interp.set_tensor(self.inp["index"], x)
            self.interp.invoke()
            prob = self.interp.get_tensor(self.out["index"])[0]
        else:
            prob = self.sess.run(None, {self.inp_name: x})[0][0]
        return float(prob[CLASSES.index("defective")])

    def classify(self, im):
        p = self.p_defective(im)
        return ("DEFECTIVE" if p >= self.threshold else "GOOD"), p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="image file or folder (searched recursively)")
    ap.add_argument("--model", default=str(HERE / "models" / "soap_cls.onnx"))
    ap.add_argument("--threshold", type=float, help="override tuned P(defective) threshold")
    ap.add_argument("--csv", help="write results to this CSV file")
    args = ap.parse_args()

    clf = SoapClassifier(args.model)
    if args.threshold is not None:
        clf.threshold = args.threshold
    src = Path(args.source)
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit(f"No images found at {src}")

    print(f"model {Path(args.model).name} | imgsz {clf.imgsz} | DEFECTIVE if P(defective) >= {clf.threshold:.2f}")
    rows, t0 = [], time.perf_counter()
    for f in files:
        label, p = clf.classify(f)
        rows.append((str(f), label, round(p, 4)))
        print(f"{label:<9}  P(def)={p:.3f}  {f}")
    dt = (time.perf_counter() - t0) / len(files) * 1000
    n_def = sum(r[1] == "DEFECTIVE" for r in rows)
    print(f"\n{len(files)} image(s): {n_def} defective, {len(files) - n_def} good  ({dt:.0f} ms/image)")
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "label", "p_defective"])
            w.writerows(rows)
        print("wrote", args.csv)


if __name__ == "__main__":
    main()
