"""Generate all report graphs and score tables into report/ (figures/*.png, scores/*.csv|md|png).

    .venv\\Scripts\\python make_report.py

Uses the results already produced by train.py / lobo.py, and re-scores every image with the ONNX model
so there is a per-image score for all 883 photos (train, val and test).
"""
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from soaplib import ROOT, OnnxSoapClassifier, binary_metrics

REPORT = ROOT / "report"
FIG, SCO = REPORT / "figures", REPORT / "scores"

# validated categorical slots (reference palette, light surface)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
GOOD_C, DEF_C = BLUE, ORANGE

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "figure.dpi": 150,
})


def save(fig, name, layout=True):
    if layout:
        fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)
    print("  figure", name)


def write_csv(path, rows, header):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print("  scores", path.name)


def auc_roc(y, p):
    order = np.argsort(-p)
    y = y[order]
    tpr = np.concatenate([[0], np.cumsum(y) / y.sum()])
    fpr = np.concatenate([[0], np.cumsum(~y) / (~y).sum()])
    return fpr, tpr


def main():
    for d in (FIG, SCO):
        d.mkdir(parents=True, exist_ok=True)
    res = json.loads((ROOT / "outputs/test_results.json").read_text())
    audit = json.loads((ROOT / "outputs/audit.json").read_text())
    manifest = json.loads((ROOT / "datasets/soap_split/manifest.json").read_text())
    thr = res["threshold"]

    # ---------------------------------------------------------------- per-image scores (all 883)
    clf = OnnxSoapClassifier(ROOT / "models/soap_cls.onnx")
    p_all = clf.p_defective([ROOT / m["src"] for m in manifest])
    rows = []
    for m, p in zip(manifest, p_all):
        pred = "defective" if p >= thr else "good"
        rows.append([m["split"], m["brand"], Path(m["src"]).name, m["cls"], f"{p:.4f}", pred, int(pred == m["cls"])])
    write_csv(SCO / "per_image_scores_all.csv", rows,
              ["split", "brand", "file", "true_class", "p_defective", "predicted", "correct"])
    split = np.array([m["split"] for m in manifest])
    y_all = np.array([m["cls"] == "defective" for m in manifest])

    # ---------------------------------------------------------------- 1. dataset counts
    counts = audit["counts"]
    brands = [c["brand"] for c in counts]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    yy = np.arange(len(brands))
    h = 0.38
    ax.barh(yy - h / 2 - 0.01, [c["good"] for c in counts], h, color=GOOD_C, label="good")
    ax.barh(yy + h / 2 + 0.01, [c["defective"] for c in counts], h, color=DEF_C, label="defective")
    for i, c in enumerate(counts):
        ax.text(c["good"] + 0.5, i - h / 2, str(c["good"]), va="center", fontsize=8, color=INK2)
        ax.text(c["defective"] + 0.5, i + h / 2, str(c["defective"]), va="center", fontsize=8, color=INK2)
    ax.set_yticks(yy, brands); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("images"); ax.legend(loc="lower right")
    ax.set_title(f"Dataset: images per brand and class (total {sum(c['good'] + c['defective'] for c in counts)})")
    save(fig, "01_dataset_counts.png")

    # split sizes
    fig, ax = plt.subplots(figsize=(6, 3))
    sp = ["train", "val", "test"]
    g = [int(((split == s) & ~y_all).sum()) for s in sp]
    dfc = [int(((split == s) & y_all).sum()) for s in sp]
    x = np.arange(3)
    ax.bar(x - 0.2, g, 0.38, color=GOOD_C, label="good")
    ax.bar(x + 0.2, dfc, 0.38, color=DEF_C, label="defective")
    for i in range(3):
        ax.text(x[i] - 0.2, g[i] + 4, g[i], ha="center", fontsize=8, color=INK2)
        ax.text(x[i] + 0.2, dfc[i] + 4, dfc[i], ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, [f"{s}\n({g[i] + dfc[i]})" for i, s in enumerate(sp)]); ax.grid(axis="x", visible=False)
    ax.set_ylabel("images"); ax.legend(); ax.set_title("70 / 15 / 15 split (stratified by brand and class)")
    save(fig, "02_split_sizes.png")

    # ---------------------------------------------------------------- 2. training curves
    hist = list(csv.DictReader(open(ROOT / "runs/final/results.csv")))
    ep = [int(r["epoch"]) for r in hist]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.plot(ep, [float(r["train/loss"]) for r in hist], color=BLUE, lw=2, label="training loss")
    a1.plot(ep, [float(r["val/loss"]) for r in hist], color=ORANGE, lw=2, label="validation loss")
    a1.set_xlabel("epoch"); a1.set_ylabel("cross-entropy loss"); a1.set_title("Loss per epoch"); a1.legend()
    acc = [float(r["metrics/accuracy_top1"]) * 100 for r in hist]
    a2.plot(ep, acc, color=ORANGE, lw=2, marker="o", ms=3)
    a2.set_ylim(60, 101); a2.set_xlabel("epoch"); a2.set_ylabel("accuracy (%)")
    a2.set_title("Validation accuracy per epoch")
    best = int(np.argmax(acc))
    a2.annotate(f"first 100%: epoch {ep[best]}", (ep[best], acc[best]), (ep[best] + 3, 80),
                arrowprops=dict(arrowstyle="-", color=INK2), fontsize=8, color=INK2)
    save(fig, "03_training_curves.png")
    write_csv(SCO / "training_history.csv",
              [[r["epoch"], r["train/loss"], r["val/loss"], r["metrics/accuracy_top1"], r["time"]] for r in hist],
              ["epoch", "train_loss", "val_loss", "val_accuracy", "elapsed_s"])

    # ---------------------------------------------------------------- 3. threshold sweep on validation
    vm = split == "val"
    yv, pv = y_all[vm], p_all[vm]
    ts = np.round(np.arange(0.02, 0.99, 0.01), 2)
    sweep = [binary_metrics(yv, pv, t) for t in ts]
    f2 = [(5 * m["precision_defective"] * m["recall_defective"] / (4 * m["precision_defective"] + m["recall_defective"]))
          if m["precision_defective"] + m["recall_defective"] else 0 for m in sweep]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(ts, [m["recall_defective"] for m in sweep], color=ORANGE, lw=2, label="defective recall")
    ax.plot(ts, [m["precision_defective"] for m in sweep], color=BLUE, lw=2, label="defective precision")
    ax.plot(ts, [m["accuracy"] for m in sweep], color=AQUA, lw=2, ls="--", label="accuracy")
    ax.axvline(thr, color=INK2, lw=1, ls=":")
    ax.text(thr + 0.01, 0.55, f"tuned threshold {thr:.2f}", fontsize=8, color=INK2)
    ax.axvline(0.30, color=INK2, lw=1, ls=":")
    ax.text(0.31, 0.45, "sorter default 0.30", fontsize=8, color=INK2)
    ax.set_ylim(0.4, 1.03); ax.set_xlabel("decision threshold on P(defective)"); ax.set_ylabel("score")
    ax.set_title("Validation set: effect of the decision threshold"); ax.legend(loc="lower left")
    save(fig, "04_threshold_sweep_validation.png")
    write_csv(SCO / "threshold_sweep_validation.csv",
              [[t, f"{m['accuracy']:.4f}", f"{m['precision_defective']:.4f}", f"{m['recall_defective']:.4f}",
                f"{f:.4f}"] for t, m, f in zip(ts, sweep, f2)],
              ["threshold", "accuracy", "precision_defective", "recall_defective", "f2_defective"])

    # ---------------------------------------------------------------- 4. score distributions
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, s in zip(axs, sp):
        m = split == s
        for k, (cls, col) in enumerate(((False, GOOD_C), (True, DEF_C))):
            sel = m & (y_all == cls)
            ax.scatter(p_all[sel], k + rng.uniform(-0.25, 0.25, sel.sum()), s=12, color=col, alpha=0.7,
                       edgecolors=SURFACE, linewidths=0.5, label="defective" if cls else "good")
        ax.axvline(thr, color=INK2, lw=1, ls=":")
        ax.set_yticks([0, 1], ["true good", "true defective"]); ax.grid(axis="y", visible=False)
        ax.set_xlim(-0.03, 1.03); ax.set_xlabel("P(defective)")
        wrong = int(((p_all[m] >= thr) != y_all[m]).sum())
        ax.set_title(f"{s} (n={m.sum()}, {wrong} wrong)")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    fig.legend(h_, l_, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Model score for every image (dotted line = threshold {thr:.2f})", fontsize=11, fontweight="bold")
    save(fig, "05_score_distribution_all_splits.png", layout=False)

    # ---------------------------------------------------------------- 5. ROC curves val + test
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for s, col, lw in (("val", BLUE, 5), ("test", ORANGE, 2)):  # val drawn wider so it shows where they overlap
        m = split == s
        fpr, tpr = auc_roc(y_all[m], p_all[m])
        ax.plot(fpr, tpr, color=col, lw=lw, label=f"{s} (AUC {np.trapezoid(tpr, fpr):.3f})", drawstyle="steps-post")
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
    ax.set_xlabel("false positive rate (good called defective)"); ax.set_ylabel("true positive rate (defects caught)")
    ax.set_title("ROC curve (val and test overlap: both perfect)", fontsize=10); ax.legend(loc="lower right"); ax.set_aspect("equal")
    save(fig, "06_roc_curve.png")

    # ---------------------------------------------------------------- 6. per-brand test accuracy
    pb = res["test_per_brand"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    names = list(pb)
    corr = [pb[b]["tp"] + pb[b]["tn"] for b in names]
    tot = [pb[b]["n"] for b in names]
    yy = np.arange(len(names))
    ax.barh(yy, [c / t * 100 for c, t in zip(corr, tot)], 0.6, color=BLUE)
    for i, (c, t) in enumerate(zip(corr, tot)):
        ax.text(101, i, f"{c}/{t}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(yy, names); ax.invert_yaxis(); ax.set_xlim(0, 110); ax.grid(axis="y", visible=False)
    ax.set_xlabel("test accuracy (%)"); ax.set_title("Test accuracy per brand (final model)")
    save(fig, "07_test_accuracy_per_brand.png")
    write_csv(SCO / "test_per_brand.csv",
              [[b, m["n"], m["tp"] + m["fn"], m["tn"] + m["fp"], f"{m['accuracy']:.4f}", f"{m['recall_defective']:.4f}",
                f"{m['recall_good']:.4f}", m["tp"], m["fn"], m["fp"], m["tn"]] for b, m in pb.items()],
              ["brand", "n", "n_defective", "n_good", "accuracy", "recall_defective", "recall_good", "tp", "fn", "fp", "tn"])

    # ---------------------------------------------------------------- 7. leave-one-brand-out
    lobo = [json.loads(p.read_text()) for p in sorted((ROOT / "outputs/lobo").glob("*.json"))]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    yy = np.arange(len(lobo))
    for key, col, mk, lab, off in (("accuracy", BLUE, "o", "accuracy", -0.27),
                                   ("recall_defective", ORANGE, "s", "defective recall", 0.0),
                                   ("recall_good", AQUA, "^", "good recall", 0.27)):
        ax.scatter([r["test"][key] * 100 for r in lobo], yy + off, s=55, color=col, marker=mk, label=lab,
                   edgecolors=SURFACE, linewidths=1.5, zorder=3)
    ax.set_yticks(yy, [r["brand"] for r in lobo]); ax.invert_yaxis(); ax.set_xlim(-5, 105)
    ax.set_xlabel("% on the held-out brand"); ax.grid(axis="y", visible=False)
    mean_acc = np.mean([r["test"]["accuracy"] for r in lobo]) * 100
    ax.axvline(mean_acc, color=INK2, lw=1, ls=":")
    ax.text(mean_acc + 1, len(lobo) - 0.4, f"mean accuracy {mean_acc:.1f}%", fontsize=8, color=INK2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax.set_title("Leave-one-brand-out: model tested on a brand it never saw")
    save(fig, "08_leave_one_brand_out.png")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(yy, [r["auc"] for r in lobo], 0.6, color=BLUE)
    for i, r in enumerate(lobo):
        ax.text(r["auc"] + 0.01, i, f"{r['auc']:.3f}", va="center", fontsize=8, color=INK2)
    ax.axvline(0.5, color=INK2, lw=1, ls=":"); ax.text(0.51, -0.7, "chance (0.5)", fontsize=8, color=INK2)
    ax.set_yticks(yy, [r["brand"] for r in lobo]); ax.invert_yaxis(); ax.set_xlim(0, 1.1)
    ax.grid(axis="y", visible=False); ax.set_xlabel("ROC AUC on the held-out brand")
    ax.set_title("Leave-one-brand-out: how well defects are ranked above good bars")
    save(fig, "09_leave_one_brand_out_auc.png")
    write_csv(SCO / "leave_one_brand_out.csv",
              [[r["brand"], r["test"]["n"], r["test"]["tp"] + r["test"]["fn"], r["test"]["tn"] + r["test"]["fp"],
                f"{r['test']['accuracy']:.4f}", f"{r['test']['recall_defective']:.4f}",
                f"{r['test']['precision_defective']:.4f}", f"{r['test']['recall_good']:.4f}", f"{r['auc']:.4f}",
                r["threshold"], r["test"]["tp"], r["test"]["fn"], r["test"]["fp"], r["test"]["tn"]] for r in lobo],
              ["held_out_brand", "n", "n_defective", "n_good", "accuracy", "recall_defective", "precision_defective",
               "recall_good", "auc", "threshold", "tp", "fn", "fp", "tn"])

    # ---------------------------------------------------------------- 8. copy existing figures
    for src, dst in [("outputs/confusion_test.png", "10_confusion_matrix_test.png"),
                     ("runs/final/confusion_matrix.png", "11_ultralytics_confusion_matrix_val.png"),
                     ("runs/final/confusion_matrix_normalized.png", "12_ultralytics_confusion_matrix_val_normalized.png"),
                     ("runs/final/results.png", "13_ultralytics_training_results.png"),
                     ("runs/final/train_batch0.jpg", "14_augmented_training_batch_example.jpg"),
                     ("runs/final/val_batch0_pred.jpg", "15_validation_predictions_example.jpg"),
                     ("outputs/gradcam/gradcam_overview.png", "16_gradcam_overview.png")]:
        if (ROOT / src).exists():
            shutil.copy2(ROOT / src, FIG / dst)
    (FIG / "gradcam_individual").mkdir(exist_ok=True)
    for p in (ROOT / "outputs/gradcam").glob("*_cam.png"):
        shutil.copy2(p, FIG / "gradcam_individual" / p.name)

    # ---------------------------------------------------------------- 9. summary scores (md + json + image)
    summary = {}
    for s in sp:
        m = split == s
        summary[s] = binary_metrics(y_all[m], p_all[m], thr)
        fpr, tpr = auc_roc(y_all[m], p_all[m])
        summary[s]["auc"] = float(np.trapezoid(tpr, fpr))
    summary["test_at_threshold_0.30"] = binary_metrics(y_all[split == "test"], p_all[split == "test"], 0.30)
    lob_mean = {k: float(np.mean([r["test"][k] for r in lobo]))
                for k in ("accuracy", "recall_defective", "precision_defective", "recall_good")}
    lob_mean["auc"] = float(np.mean([r["auc"] for r in lobo]))
    summary["leave_one_brand_out_mean"] = lob_mean
    summary["threshold"] = thr
    (SCO / "summary_scores.json").write_text(json.dumps(summary, indent=1))

    def row(name, m):
        return (f"| {name} | {m['n']} | {m['accuracy'] * 100:.1f}% | {m['precision_defective'] * 100:.1f}% | "
                f"{m['recall_defective'] * 100:.1f}% | {m['precision_good'] * 100:.1f}% | {m['recall_good'] * 100:.1f}% | "
                f"{m['tp']} | {m['fn']} | {m['fp']} | {m['tn']} |")

    md = [f"# Soap sorter – all scores\n", f"Decision rule: DEFECTIVE if P(defective) ≥ {thr:.2f} (tuned on validation).\n",
          "## Final model: train / validation / test\n",
          "| Split | n | Accuracy | Defective precision | Defective recall | Good precision | Good recall | TP | FN | FP | TN |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    md += [row(s, summary[s]) for s in sp]
    md += [row("test @ threshold 0.30", summary["test_at_threshold_0.30"])]
    md += ["", f"ROC AUC: train {summary['train']['auc']:.3f}, validation {summary['val']['auc']:.3f}, "
               f"test {summary['test']['auc']:.3f}", "",
           "TP = defective caught, FN = defective missed, FP = good wrongly rejected, TN = good accepted.", "",
           "## Test accuracy per brand\n", "| Brand | n | Accuracy | Defective recall | Good recall |", "|---|---|---|---|---|"]
    md += [f"| {b} | {m['n']} | {m['accuracy'] * 100:.0f}% | {m['recall_defective'] * 100:.0f}% | {m['recall_good'] * 100:.0f}% |"
           for b, m in pb.items()]
    md += ["", "## Leave-one-brand-out\n", (ROOT / "outputs/lobo_summary.md").read_text(), "",
           "## Training history\n", "| Epoch | Train loss | Val loss | Val accuracy |", "|---|---|---|---|"]
    md += [f"| {r['epoch']} | {float(r['train/loss']):.4f} | {float(r['val/loss']):.4f} | "
           f"{float(r['metrics/accuracy_top1']) * 100:.1f}% |" for r in hist]
    md += ["", "## Test images the model got wrong\n"]
    md += [f"- {e['src']} (true {e['true']}, P(defective) {e['p_defective']:.3f})" for e in res["test_errors"]] or ["- none"]
    md += ["", "Per-image scores for all 883 photos: `per_image_scores_all.csv`."]
    (SCO / "SCORES.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("  scores SCORES.md")

    # image versions of the score tables
    def table_png(title, header, body, name, col_w=None):
        fig_h = 1.0 + 0.38 * (len(body) + 1)
        fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(header)), fig_h))
        ax.axis("off")
        t = ax.table(cellText=body, colLabels=header, loc="center", cellLoc="center", colWidths=col_w)
        t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.6)
        for (r, c), cell in t.get_celld().items():
            cell.set_edgecolor(GRID)
            if r == 0:
                cell.set_text_props(weight="bold", color=INK); cell.set_facecolor("#f0efec")
            else:
                cell.set_facecolor(SURFACE)
        ax.set_title(title, fontweight="bold", pad=6)
        fig.tight_layout(); fig.savefig(SCO / name); plt.close(fig)
        print("  scores", name)

    hdr = ["Split", "n", "Accuracy", "Def. precision", "Def. recall", "Good recall", "TP", "FN", "FP", "TN", "AUC"]
    body = [[s, summary[s]["n"], f"{summary[s]['accuracy'] * 100:.1f}%", f"{summary[s]['precision_defective'] * 100:.1f}%",
             f"{summary[s]['recall_defective'] * 100:.1f}%", f"{summary[s]['recall_good'] * 100:.1f}%", summary[s]["tp"],
             summary[s]["fn"], summary[s]["fp"], summary[s]["tn"], f"{summary[s]['auc']:.3f}"] for s in sp]
    table_png(f"Final model scores (threshold {thr:.2f})", hdr, body, "scores_train_val_test.png")
    table_png("Test scores per brand", ["Brand", "n", "Accuracy", "Defective recall", "Good recall", "Errors"],
              [[b, m["n"], f"{m['accuracy'] * 100:.0f}%", f"{m['recall_defective'] * 100:.0f}%",
                f"{m['recall_good'] * 100:.0f}%", m["fn"] + m["fp"]] for b, m in pb.items()], "scores_test_per_brand.png")
    table_png("Leave-one-brand-out scores", ["Held-out brand", "n", "Accuracy", "Def. recall", "Def. precision",
                                             "Good recall", "AUC"],
              [[r["brand"], r["test"]["n"], f"{r['test']['accuracy'] * 100:.1f}%",
                f"{r['test']['recall_defective'] * 100:.1f}%", f"{r['test']['precision_defective'] * 100:.1f}%",
                f"{r['test']['recall_good'] * 100:.1f}%", f"{r['auc']:.3f}"] for r in lobo]
              + [["MEAN", "", f"{lob_mean['accuracy'] * 100:.1f}%", f"{lob_mean['recall_defective'] * 100:.1f}%",
                  f"{lob_mean['precision_defective'] * 100:.1f}%", f"{lob_mean['recall_good'] * 100:.1f}%",
                  f"{lob_mean['auc']:.3f}"]], "scores_leave_one_brand_out.png")
    print(f"\nreport written to {REPORT}")


if __name__ == "__main__":
    main()
