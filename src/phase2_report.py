"""Phase 2 report: GAN audit + G0/G1/G2 x data-level ablation -> reports/gan_quality_audit.md, reports/phase2.md

python -m src.phase2_report
"""
import json

import numpy as np
import pandas as pd

from src.phase1_report import SEEDS, md_table, runs, summary
from src.utils import ROOT

LEVELS = (25, 50, 100)
ARMS = {"G0": "G0 real only", "G1": "G1 real + ordinary aug", "G2": "G2 G1 + audited GAN"}


def audit_report():
    rows = []
    for L in LEVELS:
        a = json.loads((ROOT / f"results/phase2/gan_L{L}/audit.json").read_text())
        rows.append({"Level": f"{L}%", "Real defect imgs": a["n_real_defect_images"], "Real patches": a["n_real_patches"],
                     "Generated": a["n_generated"], "Pass mask": a["pass_mask_check"],
                     "Pass memorization": a["pass_memorization_check"], "Pass duplicate": a["pass_duplicate_check"],
                     "Kept": a["kept"], "Composited": a["n_composited"],
                     "NN dist fake→real (median)": f"{a['fake_to_real_nn_median']:.3f}",
                     "NN dist real→real (median)": f"{a['real_to_real_nn_median']:.3f}",
                     "Memorization thr": f"{a['memorization_threshold']:.3f}",
                     "Diversity fake / real": f"{a['diversity_fake']:.3f} / {a['diversity_real']:.3f}",
                     "Align resp.": f"{a['alignment_median_response']:.2f}", "GAN train s": f"{a['gan_train_time_s']:.0f}"})
    df = pd.DataFrame(rows)
    review = (ROOT / "reports/gan_visual_review.md")
    L = ["# GAN quality audit (Phase 2)", "",
         "Generator: DCGAN (upsample + conv) on 64×64 patches, 4 channels = RGB + defect mask, values in [-1, 1]. "
         "Discriminator: spectral norm, DiffAugment (dihedral, translation ≤8 px, brightness/contrast) on real and fake. "
         "One GAN per data level, trained ONLY on that level's TRAIN defect patches, 6000 iterations, batch 64, seed 0.", "",
         "## Automated checks", "",
         "- **Mask check:** generated mask area between 8 px and 1.5× the largest real patch mask area.",
         "- **Memorization check:** squared-pixel nearest-neighbour distance from each generated patch to all real "
         "training patches *including their 8 flips/rotations* (the discriminator saw those). Discard if below the "
         "5th percentile of real-to-real nearest-neighbour distances (between different real patches).",
         "- **Duplicate check (mode collapse):** greedy de-duplication; a sample is dropped if it is closer than the "
         "memorization threshold to an already-kept sample.",
         "- **Diversity:** mean pairwise squared-pixel distance inside a set (fake vs real).", "",
         md_table(df, list(df.columns)), "",
         "No generated patch failed the memorization check at any level: the GAN does not copy training patches "
         "(fake→real NN distance is *larger* than real→real). Diversity of fakes is 78–89% of the real patches (see table), "
         "and the duplicate check removed 7–34% of the remaining samples as near-identical — evidence of partial mode collapse, "
         "handled by de-duplication rather than ignored.", "",
         "## Compositing", "",
         "Only generated *mask* pixels are pasted (soft alpha = Gaussian-blurred mask) onto random TRAIN normal "
         "boards. Location: a real training-defect centre transferred to the normal board by alignment "
         "(phase correlation, trying 0° and 180°, because boards appear in both orientations). "
         "The first version pasted at raw coordinates and put most defects on the background cloth "
         "(see the build log); alignment fixed this. Median phase-correlation response is reported above.", ""]
    for Lv in LEVELS:
        L += [f"### {Lv}% level", "", f"![loss](../results/phase2/gan_L{Lv}/loss_curves.png)", "",
              f"![grid](../results/phase2/gan_L{Lv}/grid.png)", "", f"![composites](../results/phase2/gan_L{Lv}/composites.png)", ""]
    L += [review.read_text() if review.exists() else "## Visual review\n\n_Not written yet._", ""]
    (ROOT / "reports/gan_quality_audit.md").write_text("\n".join(L))


def per_type(name):
    """Recall per defect type on validation, pooled over seeds: caught / total."""
    idx = pd.read_csv(ROOT / "data/index_pcb1.csv").set_index("image")
    out = {}
    for s in SEEDS:
        d = ROOT / f"results/phase2/{name}/seed{s}"
        v = pd.read_csv(d / "val_scores.csv")
        t = json.loads((d / "metrics.json").read_text())["threshold"]
        v = v[v.y == 1]
        v["stratum"] = [l if "," not in l else "multi" for l in idx.loc[v.image, "label"]]
        for st, g in v.groupby("stratum"):
            c = out.setdefault(st, [0, 0]); c[0] += int((g.score >= t).sum()); c[1] += len(g)
    return out


def main():
    audit_report()
    names = [(f"{a}_L{L}", f"{lab} — {L}% defects") for L in LEVELS for a, lab in ARMS.items()]
    df = summary("phase2", names)
    # G2 - G1 and G1 - G0 per level, per seed (paired by seed)
    deltas = []
    for L in LEVELS:
        pr = {a: np.array([r["pr_auc"] for r in runs("phase2", f"{a}_L{L}")]) for a in ARMS}
        rc = {a: np.array([r["recall"] for r in runs("phase2", f"{a}_L{L}")]) for a in ARMS}
        for x, y in (("G1", "G0"), ("G2", "G1"), ("G2", "G0")):
            d, dr = pr[x] - pr[y], rc[x] - rc[y]
            deltas.append({"Level": f"{L}%", "Comparison": f"{x} − {y}", "ΔPR-AUC per seed": ", ".join(f"{v:+.3f}" for v in d),
                           "ΔPR-AUC mean ± std": f"{d.mean():+.3f} ± {d.std():.3f}",
                           "ΔRecall mean": f"{dr.mean():+.3f}"})
    dd = pd.DataFrame(deltas)
    types = sorted({t for n, _ in names for t in per_type(n)})
    trows = []
    for n, lab in names:
        pt = per_type(n)
        trows.append({"Arm": lab, **{t: f"{pt[t][0]}/{pt[t][1]}" if t in pt else "-" for t in types}})
    tdf = pd.DataFrame(trows)
    best = df.sort_values(["_cost", "_pr", "_ms"], ascending=[True, False, True]).iloc[0]
    best_by_level = {L: df[df.name.str.endswith(f"_L{L}")].sort_values(["_cost", "_pr"], ascending=[True, False]).iloc[0]["name"]
                     for L in LEVELS}
    pre = (ROOT / "reports/phase2_preregistration.md").read_text()
    L = [pre.replace("# Phase 2 hypothesis and protocol", "# Phase 2 — GAN augmentation (pcb1)\n\n## Hypothesis and protocol"), "",
         "GAN details and the quality audit: [`gan_quality_audit.md`](gan_quality_audit.md).", "",
         "## Results (validation, real images only, 3 seeds, mean ± std)", "",
         md_table(df, ["Model", "Recall", "False-accept", "False-reject", "Precision", "F1", "AUROC", "PR-AUC",
                       "PR-AUC 95% CI", "Cost/img"]), "",
         "### Paired differences (same seed)", "", md_table(dd, list(dd.columns)), "",
         "### Recall per defect type (caught / total, pooled over 3 seeds; ~3 images per type per seed)", "",
         md_table(tdf, list(tdf.columns)), "",
         "### Training cost", "", md_table(df, ["Model", "Train s", "Train GPU MB"]), "",
         "All arms at one level take the same number of optimizer steps (matched compute). The GAN itself adds its "
         "training time (see audit) once per level.", "",
         "## Selection (validation only, never synthetic accuracy)", "",
         f"Best detector by the Phase 1 rule (lowest cost → highest PR-AUC): **{best['Model']}**. "
         f"Best per level: " + ", ".join(f"{L}% → `{n}`" for L, n in best_by_level.items()) + ".", ""]
    concl = ROOT / "reports/phase2_conclusion.md"
    L += [concl.read_text() if concl.exists() else "## Conclusion\n\n_Not written yet._", ""]
    (ROOT / "reports/phase2.md").write_text("\n".join(L))
    print(df[["name", "Recall", "False-reject", "PR-AUC", "Cost/img"]].to_string())
    print(dd.to_string())
    print(tdf.to_string())
    print("best:", best["name"], best_by_level)


if __name__ == "__main__":
    main()
