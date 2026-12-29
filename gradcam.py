"""Grad-CAM heatmaps for the trained classifier -> outputs/gradcam/.

    .venv\\Scripts\\python gradcam.py              # picks test images: correct + misclassified, both classes
    .venv\\Scripts\\python gradcam.py img1.jpg ...  # specific images

Grad-CAM is taken on the classification head's 1x1 conv (last spatial feature map, 10x10 at 320 px),
explaining the PREDICTED class (logit difference predicted-minus-other), so red = evidence for the
label the model chose.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from ultralytics import YOLO

from soaplib import ROOT, letterbox, preprocess

OUT = ROOT / "outputs" / "gradcam"


def gradcam(net, x, thr):
    """Returns (cam HxW in 0-1, P(defective)) for a 1x3xHxW tensor, explaining the predicted class."""
    layers = net.model
    head = layers[-1]
    feats = x
    for m in layers[:-1]:
        feats = m(feats)
    a = head.conv(feats)
    a.retain_grad()
    logits = head.linear(head.pool(a).flatten(1))
    p_def = float(torch.softmax(logits.detach(), 1)[0, 0])
    sign = 1.0 if p_def >= thr else -1.0  # index 0 = defective, 1 = good
    target = sign * (logits[0, 0] - logits[0, 1])
    net.zero_grad()
    target.backward()
    w = a.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().numpy(), p_def


def main():
    meta = json.loads((ROOT / "models/soap_cls.json").read_text())
    imgsz, thr = meta["imgsz"], meta["threshold_p_defective"]
    net = YOLO(str(ROOT / "models/soap_cls.pt")).model.float().eval()
    for p in net.parameters():
        p.requires_grad_(True)

    if len(sys.argv) > 1:
        picks = [(Path(a), "?") for a in sys.argv[1:]]
    else:
        res = json.loads((ROOT / "outputs/test_results.json").read_text())
        man = [m for m in json.loads((ROOT / "datasets/soap_split/manifest.json").read_text()) if m["split"] == "test"]
        wrong = {e["src"] for e in res["test_errors"]}
        rng = np.random.default_rng(0)
        picks = []
        for cls in ("defective", "good"):
            ok = [m for m in man if m["cls"] == cls and m["src"] not in wrong]
            brands_seen, chosen = set(), []
            for m in rng.permutation(len(ok)):  # spread across brands
                if ok[m]["brand"] not in brands_seen:
                    brands_seen.add(ok[m]["brand"]); chosen.append(ok[m])
                if len(chosen) == 6:
                    break
            picks += [(ROOT / m["src"], cls) for m in chosen]
        picks += [(ROOT / e["src"], e["true"]) for e in res["test_errors"][:6]]

    OUT.mkdir(parents=True, exist_ok=True)
    tiles = []
    for path, true in picks:
        x = torch.from_numpy(preprocess(path, imgsz))
        cam, p = gradcam(net, x, thr)
        img = np.asarray(letterbox(Image.open(path)).resize((imgsz, imgsz)))
        pred = "DEFECTIVE" if p >= thr else "GOOD"
        fig, ax = plt.subplots(1, 2, figsize=(6, 3.2), dpi=130)
        ax[0].imshow(img); ax[1].imshow(img); ax[1].imshow(cam, cmap="jet", alpha=0.45)
        for a in ax:
            a.axis("off")
        fig.suptitle(f"{path.stem} | true {true} | pred {pred} (P(def)={p:.2f})", fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / f"{path.stem}_cam.png"); plt.close(fig)
        tiles.append((img, cam, f"{path.stem}\ntrue {true} / pred {pred.lower()} ({p:.2f})"))

    # one overview figure for the report
    cols = 4
    rows = int(np.ceil(len(tiles) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.3), dpi=130)
    for a in np.ravel(axs):
        a.axis("off")
    for a, (img, cam, title) in zip(np.ravel(axs), tiles):
        a.imshow(img); a.imshow(cam, cmap="jet", alpha=0.45); a.set_title(title, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "gradcam_overview.png"); plt.close(fig)
    print(f"wrote {len(tiles)} heatmaps + gradcam_overview.png to {OUT}")


if __name__ == "__main__":
    main()
