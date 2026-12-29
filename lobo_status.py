"""Progress of a running lobo.py:  .venv\\Scripts\\python lobo_status.py   (add --watch to refresh every 30 s)"""
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BRANDS = ["brandA", "brandB", "brandC", "brandD", "brandE", "dettol", "dove", "fiama",
          "hamam", "lifeboy", "mysore", "patanjali", "rin", "vim"]
EPOCHS = 12


def status():
    done = {p.stem: json.loads(p.read_text()) for p in (ROOT / "outputs" / "lobo").glob("*.json")}
    lines = [f"Leave-one-brand-out: {len(done)}/{len(BRANDS)} brands done"]
    fold_secs, cur, cur_ep = [], None, 0
    for b in BRANDS:
        if b in done:
            t = done[b]["test"]
            lines.append(f"  done     {b:<10} acc {t['accuracy']:.3f}  def-recall {t['recall_defective']:.3f}"
                         f"  good-recall {t['recall_good']:.3f}")
        elif (ROOT / "runs" / f"lobo_{b}" / "results.csv").exists():
            rows = list(csv.DictReader(open(ROOT / "runs" / f"lobo_{b}" / "results.csv")))
            cur, cur_ep = b, len(rows)
            if rows:
                fold_secs.append(float(rows[-1]["time"]) / len(rows) * EPOCHS + 30)
            lines.append(f"  RUNNING  {b:<10} epoch {cur_ep}/{EPOCHS}")
    remaining_folds = len(BRANDS) - len(done) - (1 if cur else 0)
    per_fold = fold_secs[0] if fold_secs else 8.5 * 60
    eta = remaining_folds * per_fold + (per_fold * (1 - cur_ep / EPOCHS) if cur else 0)
    pct = (len(done) + (cur_ep / EPOCHS if cur else 0)) / len(BRANDS) * 100
    lines.append(f"Overall {pct:.0f}% complete, ~{eta / 60:.0f} min left")
    return "\n".join(lines)


if __name__ == "__main__":
    if "--watch" in sys.argv:
        while True:
            print("\033[2J\033[H" + time.strftime("%H:%M:%S  ") + status(), flush=True)
            time.sleep(30)
    else:
        print(status())
