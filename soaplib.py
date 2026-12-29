"""Shared helpers: dataset indexing/audit, splitting, ONNX inference, metrics."""
import hashlib
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLASSES = ["defective", "good"]  # Ultralytics sorts class folders alphabetically -> index 0 = defective
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPECTED_BRANDS = ["brandA", "brandB", "brandC", "brandD", "brandE", "dettol", "dove", "fiama",
                   "hamam", "lifeboy", "mysore", "patanjali", "rin", "vim"]


def index_dataset(data_dir=DATA):
    """Return list of dicts {path, brand, cls} for every image under data/<cls>/<brand>_<cls>/."""
    items, problems = [], []
    for cls in CLASSES:
        cls_dir = Path(data_dir) / cls
        if not cls_dir.is_dir():
            problems.append(f"missing class folder: {cls_dir}")
            continue
        for d in sorted(p for p in cls_dir.iterdir() if p.is_dir()):
            m = re.fullmatch(rf"(.+)_{cls}", d.name)
            if not m:
                problems.append(f"folder name does not match <brand>_{cls}: {d}")
                continue
            for f in sorted(d.rglob("*")):
                if f.is_file():
                    if f.suffix.lower() in IMG_EXT:
                        items.append({"path": f, "brand": m.group(1), "cls": cls})
                    else:
                        problems.append(f"non-image file ignored: {f}")
    return items, problems


def audit(items, near_dup_mad=2.0):
    """Check images open, find exact (md5) and near duplicates. Returns a report dict.

    Near duplicates: mean absolute grey-level difference < near_dup_mad (0-255 scale) between
    128x72 thumbnails. Perceptual hashes don't work here because the shared leather background
    dominates every frame (pHash matched different brands/labels); at MAD < 2 every hit is
    within one brand+class, i.e. burst frames of the same bar."""
    corrupt, sizes, md5s, thumbs, ok = [], defaultdict(int), defaultdict(list), [], []
    for it in items:
        p = it["path"]
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                im = im.convert("RGB")
                sizes[im.size] += 1
                thumbs.append(np.asarray(im.convert("L").resize((128, 72)), dtype=np.float32).ravel())
                ok.append(it)
        except Exception as e:  # noqa: BLE001
            corrupt.append(f"{p}: {e}")
            continue
        md5s[hashlib.md5(p.read_bytes()).hexdigest()].append(it)

    exact = [[str(i["path"]) for i in g] for g in md5s.values() if len(g) > 1]
    near = []
    X = np.stack(thumbs)
    for a in range(len(X)):
        d = np.abs(X[a + 1:] - X[a]).mean(1)
        for off in np.flatnonzero(d < near_dup_mad):
            ia, ib = ok[a], ok[a + 1 + off]
            near.append({"a": str(ia["path"]), "b": str(ib["path"]), "mad": round(float(d[off]), 2),
                         "cross_label": ia["cls"] != ib["cls"], "cross_brand": ia["brand"] != ib["brand"]})
    return {
        "corrupt": corrupt,
        "image_sizes": {f"{w}x{h}": n for (w, h), n in sizes.items()},
        "exact_duplicate_groups": exact,
        "near_duplicate_pairs": near,
    }


def counts_table(items):
    brands = sorted({i["brand"] for i in items})
    rows = []
    for b in brands:
        g = sum(1 for i in items if i["brand"] == b and i["cls"] == "good")
        d = sum(1 for i in items if i["brand"] == b and i["cls"] == "defective")
        rows.append((b, g, d))
    return rows


def duplicate_groups(items, report):
    """Union-find over exact + near duplicates so a duplicate cluster always lands in one split."""
    parent = {str(i["path"]): str(i["path"]) for i in items}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        if a in parent and b in parent:
            parent[find(a)] = find(b)

    for g in report["exact_duplicate_groups"]:
        for p in g[1:]:
            union(g[0], p)
    for pr in report["near_duplicate_pairs"]:
        union(pr["a"], pr["b"])
    return {str(i["path"]): find(str(i["path"])) for i in items}


def stratified_split(items, group_of, ratios=(0.70, 0.15, 0.15), seed=42):
    """Split each (brand, class) stratum 70/15/15, keeping duplicate clusters together."""
    rng = random.Random(seed)
    strata = defaultdict(lambda: defaultdict(list))
    for it in items:
        strata[(it["brand"], it["cls"])][group_of[str(it["path"])]].append(it)
    out = {"train": [], "val": [], "test": []}
    for key in sorted(strata):
        groups = list(strata[key].values())
        rng.shuffle(groups)
        n = sum(len(g) for g in groups)
        n_val, n_test = round(n * ratios[1]), round(n * ratios[2])
        counts = {"val": 0, "test": 0}
        for g in groups:
            if counts["test"] < n_test:
                split = "test"
            elif counts["val"] < n_val:
                split = "val"
            else:
                split = "train"
            out[split].extend(g)
            if split in counts:
                counts[split] += len(g)
    return out


LB_SIZE = 640  # frames are letterboxed to a LB_SIZE square before the model resizes to imgsz


def letterbox(im, size=LB_SIZE):
    """Pad a PIL image to a square with black (the background is dark leather), then resize.
    Keeps the whole 16:9 frame - a centre crop would clip ~1 in 4 off-centre soaps."""
    im = im.convert("RGB")
    w, h = im.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(im, ((side - w) // 2, (side - h) // 2))
    return canvas.resize((size, size), Image.BILINEAR)


def materialise(splits, dst):
    """Write letterboxed copies into YOLO classification layout dst/<split>/<cls>/<brand>__<stem>.png.
    Originals in ./data are only read, never moved or modified."""
    dst = Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    manifest = []
    for split, items in splits.items():
        for it in items:
            out = dst / split / it["cls"] / f"{it['brand']}__{it['path'].stem}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(it["path"]) as im:
                letterbox(im).save(out)
            manifest.append({"split": split, "brand": it["brand"], "cls": it["cls"],
                             "src": str(it["path"].relative_to(ROOT)), "copy": str(out.relative_to(ROOT))})
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


# ---------------- inference / metrics ----------------

def preprocess(img, imgsz):
    """Letterbox to LB_SIZE, resize to imgsz, RGB float 0-1, NCHW. Matches training exactly."""
    im = img if isinstance(img, Image.Image) else Image.open(img)
    im = letterbox(im).resize((imgsz, imgsz), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0


class OnnxSoapClassifier:
    """Runs the exported ONNX model. p_defective() returns P(defective) per image."""

    def __init__(self, onnx_path, imgsz=None):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0]
        self.imgsz = imgsz or self.inp.shape[2]

    def p_defective(self, imgs):
        out = []
        for im in imgs:
            prob = self.sess.run(None, {self.inp.name: preprocess(im, self.imgsz)})[0][0]
            out.append(float(prob[CLASSES.index("defective")]))
        return np.array(out)


def binary_metrics(y_def, p_def, thr):
    """y_def: 1 if truly defective. Predict defective when p_def >= thr."""
    y_def = np.asarray(y_def).astype(bool)
    pred = np.asarray(p_def) >= thr
    tp = int((pred & y_def).sum()); fn = int((~pred & y_def).sum())
    fp = int((pred & ~y_def).sum()); tn = int((~pred & ~y_def).sum())
    n = len(y_def)
    prec_d = tp / (tp + fp) if tp + fp else 0.0
    rec_d = tp / (tp + fn) if tp + fn else float("nan")
    prec_g = tn / (tn + fn) if tn + fn else 0.0
    rec_g = tn / (tn + fp) if tn + fp else float("nan")
    return {"n": n, "accuracy": (tp + tn) / n if n else float("nan"),
            "precision_defective": prec_d, "recall_defective": rec_d,
            "precision_good": prec_g, "recall_good": rec_g,
            "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def tune_threshold(y_def, p_def, beta=2.0):
    """Pick the threshold maximising F-beta for the defective class (beta=2 weights recall 2x).
    Among tied thresholds, take the midpoint of the best plateau for robustness."""
    grid = np.round(np.arange(0.02, 0.99, 0.01), 2)
    scores = []
    for t in grid:
        m = binary_metrics(y_def, p_def, t)
        p, r = m["precision_defective"], m["recall_defective"]
        scores.append((1 + beta**2) * p * r / (beta**2 * p + r) if p + r else 0.0)
    scores = np.array(scores)
    best = np.flatnonzero(scores >= scores.max() - 1e-9)
    # longest contiguous run of best thresholds, midpoint
    runs, start = [], best[0]
    for a, b in zip(best, best[1:]):
        if b != a + 1:
            runs.append((start, a)); start = b
    runs.append((start, best[-1]))
    lo, hi = max(runs, key=lambda r: r[1] - r[0])
    return float(grid[(lo + hi) // 2]), float(scores.max())


def plot_confusion(m, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array([[m["tp"], m["fn"]], [m["fp"], m["tn"]]])  # rows = true (defective, good)
    fig, ax = plt.subplots(figsize=(4.2, 3.8), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["defective", "good"]); ax.set_yticks([0, 1], ["defective", "good"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
