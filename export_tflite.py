"""Convert models/soap_cls.onnx -> models/soap_cls.tflite (float32) and check it matches ONNX.
Run with the separate TensorFlow venv:  .venv-tflite\\Scripts\\python export_tflite.py
"""
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from predict import SoapClassifier

ROOT = Path(__file__).resolve().parent
ONNX = ROOT / "models" / "soap_cls.onnx"


def main():
    import onnx2tf

    (ROOT / ".piptmp").mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="onnx2tf_", dir=ROOT / ".piptmp"))
    # onnx2tf rewrites its input file in place, so convert a copy and leave models/soap_cls.onnx untouched
    shutil.copy2(ONNX, tmp / "soap_cls.onnx")
    # onnx2tf otherwise downloads a pickled .npy sample from GitHub; give it a plain array of our own frames
    # (it looks in the cwd first). Shape/name are what onnx2tf expects; used only for its output sanity check.
    from PIL import Image
    frames = sorted((ROOT / "data").rglob("*_0001.*"))[:20]
    sample = np.stack([np.asarray(Image.open(f).convert("RGB").resize((128, 128)), np.float32) / 255 for f in frames])
    np.save(tmp / "calibration_image_sample_data_20x128x128x3_float32.npy", sample, allow_pickle=False)
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        onnx2tf.convert(input_onnx_file_path=str(tmp / "soap_cls.onnx"), output_folder_path=str(tmp / "out"),
                        non_verbose=True)
    finally:
        os.chdir(cwd)
    tmp_out = tmp / "out"
    shutil.copy2(tmp_out / "soap_cls_float32.tflite", ROOT / "models" / "soap_cls.tflite")
    shutil.copy2(tmp_out / "soap_cls_float16.tflite", ROOT / "models" / "soap_cls_fp16.tflite")
    shutil.rmtree(tmp, ignore_errors=True)

    # parity check on the test split (original frames)
    man = [m for m in json.loads((ROOT / "datasets/soap_split/manifest.json").read_text()) if m["split"] == "test"]
    o, t, h = (SoapClassifier(ROOT / "models" / n, ROOT / "models/soap_cls.json")
               for n in ("soap_cls.onnx", "soap_cls.tflite", "soap_cls_fp16.tflite"))
    po = np.array([o.p_defective(ROOT / m["src"]) for m in man])
    for name, c in [("tflite fp32", t), ("tflite fp16", h)]:
        pc = np.array([c.p_defective(ROOT / m["src"]) for m in man])
        flips = int(((po >= o.threshold) != (pc >= o.threshold)).sum())
        print(f"{name}: max |dP| vs ONNX = {np.abs(po - pc).max():.2e}, decision flips = {flips}/{len(man)}")


if __name__ == "__main__":
    main()
