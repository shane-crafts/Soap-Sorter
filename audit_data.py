"""Audit ./data (read-only): brand pairing, counts, corrupt files, duplicates. Writes outputs/audit.json."""
import json

from soaplib import EXPECTED_BRANDS, ROOT, audit, counts_table, index_dataset


def run_audit(verbose=True):
    items, problems = index_dataset()
    good_brands = {i["brand"] for i in items if i["cls"] == "good"}
    def_brands = {i["brand"] for i in items if i["cls"] == "defective"}
    rep = audit(items)
    rep["folder_problems"] = problems
    rep["brands_missing_good"] = sorted(def_brands - good_brands)
    rep["brands_missing_defective"] = sorted(good_brands - def_brands)
    rep["expected_brands_not_found"] = sorted(set(EXPECTED_BRANDS) - good_brands - def_brands)
    rep["unexpected_brands"] = sorted((good_brands | def_brands) - set(EXPECTED_BRANDS))
    rep["counts"] = [{"brand": b, "good": g, "defective": d} for b, g, d in counts_table(items)]
    out = ROOT / "outputs"; out.mkdir(exist_ok=True)
    (out / "audit.json").write_text(json.dumps(rep, indent=1))

    if verbose:
        print(f"{'brand':<11}{'good':>6}{'defect':>8}")
        for r in rep["counts"]:
            print(f"{r['brand']:<11}{r['good']:>6}{r['defective']:>8}")
        tg = sum(r["good"] for r in rep["counts"]); td = sum(r["defective"] for r in rep["counts"])
        print(f"{'TOTAL':<11}{tg:>6}{td:>8}   ({tg + td} images)")
        for k in ["folder_problems", "brands_missing_good", "brands_missing_defective",
                  "expected_brands_not_found", "unexpected_brands", "corrupt"]:
            print(f"{k}: {rep[k] or 'none'}")
        print("image sizes:", rep["image_sizes"])
        print("exact duplicate groups:", len(rep["exact_duplicate_groups"]))
        for g in rep["exact_duplicate_groups"]:
            print("   ", g)
        nd = rep["near_duplicate_pairs"]
        print(f"near-duplicate pairs (pixel MAD<2): {len(nd)}, "
              f"cross-label: {sum(p['cross_label'] for p in nd)}, cross-brand: {sum(p['cross_brand'] for p in nd)}")
        for p in [p for p in nd if p["cross_label"] or p["cross_brand"]][:30]:
            print("   ", p)
    return items, rep


if __name__ == "__main__":
    run_audit()
