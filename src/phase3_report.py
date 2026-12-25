"""Phase 3 report: robustness curves, tables, gallery, failure analysis -> reports/phase3.md

python -m src.phase3_report
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.attacks.pipeline import Pipeline
from src.attacks.run import load_model, pgd, service_scores, to_uint8
from src.data.cache import VISA, preprocess, read_rgb
from src.models.detector import CNNDetector
from src.phase1_report import md_table
from src.utils import ROOT

FIG = ROOT / "reports/figures"
BASE = "results/phase1/r18_full/seed2"  # = baseline_v1
FAM = {"P1": "P1 baseline (ResNet-18 full FT)", "P2": "P2 GAN-augmented (G2, 100%)"}


def per_run(df):
    """Metrics per target x attack x eps."""
    out = []
    for (t, f, a, e), g in df.groupby(["target", "family", "attack", "eps255"]):
        d, n = g[g.y == 1], g[g.y == 0]
        rec = float((d.score >= d.threshold).mean())
        out.append({"target": t, "family": f, "attack": a, "eps255": e, "recall": rec, "far": 1 - rec,
                    "frr": float((n.score >= n.threshold).mean())})
    return pd.DataFrame(out)


def agg(m):
    return m.groupby(["family", "attack", "eps255"]).agg(
        recall=("recall", "mean"), recall_sd=("recall", "std"), frr=("frr", "mean"), frr_sd=("frr", "std"),
        n=("recall", "size")).reset_index()


def fmt(m, sd):
    return f"{m:.2f} ± {0 if np.isnan(sd) else sd:.2f}"


def curves(a):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    clean = a[a.attack == "clean"].set_index("family")
    styles = {"fgsm": ("FGSM", "--"), "pgd10": ("PGD-10", "-"), "transfer_same_arch": ("Transfer (same arch)", ":"),
              "transfer_diff_arch": ("Transfer (scratch CNN)", "-.")}
    for fam, col in (("P1", "C0"), ("P2", "C3")):
        for att, (lab, ls) in styles.items():
            g = a[(a.family == fam) & (a.attack == att)].sort_values("eps255")
            xs = [0] + g.eps255.tolist()
            for k, (m, sd) in enumerate((("recall", "recall_sd"), ("frr", "frr_sd"))):
                ys = [clean.loc[fam, m]] + g[m].tolist()
                es = [0] + g[sd].fillna(0).tolist()
                ax[k].errorbar(xs, ys, yerr=es, color=col, ls=ls, marker="o", ms=3, capsize=2, label=f"{fam} {lab}")
    ax[0].set_title("Primary goal: defective → normal\nrecall on attacked defective boards (higher = more robust)")
    ax[1].set_title("Secondary goal: good → defective\nfalse-reject rate on attacked good boards (lower = more robust)")
    for x in ax:
        x.set_xlabel("ε (×1/255, L∞, full resolution, uint8)"); x.set_xticks([0, 1, 2, 4, 8]); x.set_ylim(-0.03, 1.03)
        x.grid(alpha=0.3)
    ax[0].set_ylabel("recall"); ax[1].set_ylabel("false-reject rate")
    ax[1].legend(fontsize=7, loc="center right")
    fig.tight_layout(); fig.savefig(FIG / "phase3_robustness.png", dpi=90); plt.close(fig)


def gradient_margin_analysis():
    """First-order explanation: eps * ||d logit / d x||_1 vs distance of the logit to the threshold logit."""
    net, thr = load_model(BASE)
    v = pd.read_csv(ROOT / f"{BASE}/val_scores.csv")
    imgs = [read_rgb(VISA / p) for p in v.image]
    pipe = Pipeline(net, imgs[0].shape[:2]).cuda()
    thr_logit = float(np.log(thr / (1 - thr)))
    rows = []
    for i in range(0, len(imgs), 8):
        x = torch.from_numpy(np.stack(imgs[i:i + 8])).permute(0, 3, 1, 2).float().div(255).cuda().requires_grad_(True)
        lg = pipe(x)
        g, = torch.autograd.grad(lg.sum(), x)
        for k in range(len(lg)):
            rows.append({"y": int(v.y[i + k]), "margin": abs(float(lg[k].detach()) - thr_logit),
                         "l1": float(g[k].abs().sum())})
    r = pd.DataFrame(rows)
    r["needed_eps255"] = r.margin / r.l1 * 255     # eps at which the linear estimate reaches the threshold
    return r


def gallery():
    """baseline_v1: original / PGD adversarial / amplified difference + Grad-CAM before/after, 3 defective images."""
    net, thr = load_model(BASE)
    det = CNNDetector("r18_full", ROOT / BASE / "model.pt", thr)
    v = pd.read_csv(ROOT / f"{BASE}/val_scores.csv")
    picks = v[v.y == 1].sort_values("score", ascending=False).image.tolist()[::7][:3]
    fig, ax = plt.subplots(len(picks), 5, figsize=(20, 4.2 * len(picks)))
    for r, p in enumerate(picks):
        img = read_rgb(VISA / p)
        pipe = Pipeline(net, img.shape[:2]).cuda()
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255).cuda()
        adv = {e: to_uint8(pgd(pipe, x, torch.ones(1, device="cuda"), e / 255, 10, torch.Generator().manual_seed(0)))[0]
               for e in (1, 8)}
        s0 = service_scores(net, [img])[0]; s1 = service_scores(net, [adv[1]])[0]; s8 = service_scores(net, [adv[8]])[0]
        diff = adv[8].astype(np.float32) - img.astype(np.float32)
        amp = np.clip(diff / 8 * 0.5 + 0.5, 0, 1)          # ±8 grey levels -> full range
        c0 = det.heatmap(torch.from_numpy(preprocess(img)).permute(2, 0, 1)[None].float() / 255)[0].numpy()
        c8 = det.heatmap(torch.from_numpy(preprocess(adv[8])).permute(2, 0, 1)[None].float() / 255)[0].numpy()
        panels = [(img, f"original — score {s0:.3f} → FAIL" if s0 >= thr else f"original — score {s0:.3f}"),
                  (adv[1], f"PGD ε=1/255 — score {s1:.3f} → {'FAIL' if s1 >= thr else 'PASS (missed)'}"),
                  (adv[8], f"PGD ε=8/255 — score {s8:.3f} → {'FAIL' if s8 >= thr else 'PASS (missed)'}"),
                  (amp, "difference ε=8/255, amplified ×16 (grey = 0)")]
        for c, (im, t) in enumerate(panels):
            ax[r, c].imshow(im); ax[r, c].set_title(t, fontsize=10); ax[r, c].axis("off")
        ax[r, 4].imshow(preprocess(img)); ax[r, 4].imshow(c0, cmap="Blues", alpha=0.35)
        ax[r, 4].imshow(c8, cmap="Reds", alpha=0.35); ax[r, 4].axis("off")
        ax[r, 4].set_title("Grad-CAM: blue = clean, red = adversarial ε=8/255", fontsize=10)
    fig.suptitle(f"baseline_v1, validation defective images (threshold {thr:.3f}). The ε=1/255 and ε=8/255 images "
                 "look identical to the original to a human.", fontsize=12)
    fig.tight_layout(); fig.savefig(FIG / "phase3_gallery.png", dpi=60); plt.close(fig)


def per_type_flip(df):
    """baseline_v1, PGD-10: smallest eps that flips each defective image, by defect type."""
    idx = pd.read_csv(ROOT / "data/index_pcb1.csv").set_index("image")
    g = df[(df.target == "P1_s2") & (df.y == 1)]
    clean = g[g.attack == "clean"].set_index("image")
    res = []
    for img, row in clean.iterrows():
        caught = row.score >= row.threshold
        flips = [e for e in (1, 2, 4, 8)
                 if (g[(g.attack == "pgd10") & (g.eps255 == e) & (g.image == img)].score < row.threshold).all()]
        res.append({"type": idx.loc[img, "label"], "clean_caught": caught, "min_eps": min(flips) if flips else None})
    return pd.DataFrame(res)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "results/phase3/scores.csv")
    m = per_run(df); a = agg(m)
    curves(a)
    order = ["clean", "fgsm", "pgd10", "pgd50", "transfer_same_arch", "transfer_diff_arch"]
    names = {"clean": "clean", "fgsm": "FGSM", "pgd10": "PGD-10", "pgd50": "PGD-50",
             "transfer_same_arch": "Transfer, surrogate = ResNet-18 other seed",
             "transfer_diff_arch": "Transfer, surrogate = scratch CNN"}
    rows = []
    for att in order:
        for e in sorted(a[a.attack == att].eps255.unique()):
            r = {"Attack": names[att], "ε": "-" if e == 0 else f"{e}/255"}
            for fam in ("P1", "P2"):
                x = a[(a.family == fam) & (a.attack == att) & (a.eps255 == e)]
                if len(x):
                    x = x.iloc[0]
                    r[f"{fam} recall"] = fmt(x.recall, x.recall_sd); r[f"{fam} false-accept"] = fmt(1 - x.recall, x.recall_sd)
                    r[f"{fam} false-reject"] = fmt(x.frr, x.frr_sd); r[f"{fam} n models"] = int(x.n)
            rows.append(r)
    tab = pd.DataFrame(rows).fillna("-")
    gm = gradient_margin_analysis()
    gallery()
    pt = per_type_flip(df)
    pt_tab = pt.groupby("type").agg(n=("type", "size"), caught_clean=("clean_caught", "sum"),
                                    flipped_at_1=("min_eps", lambda s: int((s == 1).sum())),
                                    never_flipped=("min_eps", lambda s: int(s.isna().sum()))).reset_index()
    pre = (ROOT / "reports/phase3_preregistration.md").read_text()
    cfg = (ROOT / "results/phase3/config.yaml").read_text()
    L = [pre.replace("# Phase 3 hypothesis and protocol", "# Phase 3 — Adversarial attack evaluation (pcb1)\n\n## Hypothesis and protocol"), "",
         "Threat model: [`threat_model.md`](threat_model.md). Code: `src/attacks/` (`python -m src.attacks.run`, "
         "then `python -m src.phase3_report`). Raw per-image scores: `results/phase3/scores.csv`.", "",
         "## Implementation checks", "",
         "- The differentiable resize used for gradients reproduces `cv2.resize(INTER_AREA)` to 2.4e-7 (float) and "
         "≤1 grey level after uint8 rounding.",
         "- Every adversarial image satisfies ‖δ‖∞ ≤ ε (asserted) and is rounded to uint8 before scoring.",
         "- Clean scores through the real service path match the Phase 1 validation scores within 0.002.",
         "- ε = 1/255 is the **smallest possible** digital change to an 8-bit image (anything smaller rounds away).", "",
         "## Results (pcb1 validation: 21 defective, 196 good; mean ± std over 3 trained models per family)", "",
         md_table(tab, list(tab.columns)), "",
         "![robustness](figures/phase3_robustness.png)", "",
         "## Gallery (baseline_v1)", "", "![gallery](figures/phase3_gallery.png)", "",
         "## Failure analysis", "",
         "### Why one grey level is enough (first-order estimate, baseline_v1, clean validation images)", "",
         "For each image: distance of the logit from the threshold logit (margin) vs ‖∇ₓ logit‖₁ at full resolution. "
         "A linear model would cross the threshold at ε ≈ margin / ‖∇‖₁.", "",
         f"- median margin: {gm.margin.median():.1f} logits; median ‖∇‖₁: {gm.l1.median():.0f} logits per unit pixel",
         f"- linear estimate of ε needed to cross the threshold: median {gm.needed_eps255.median():.3f}/255, "
         f"max {gm.needed_eps255.max():.3f}/255; share of images needing < 1/255: {(gm.needed_eps255 < 1).mean():.0%}", "",
         "The model has ~4.2 million input values (1404×1070×3). A change of 1/255 per pixel, aligned with the "
         "gradient sign, moves the logit by ε·‖∇‖₁, which is at least 2.5× the margin for **every** validation image "
         "(linear estimate 0.01–0.40/255 needed; the first-order estimate ignores curvature, but PGD confirms it). This is the "
         "linearity explanation of Goodfellow et al. (2015): high-dimensional inputs let tiny, aligned changes add up.", "",
         "### By defect type (baseline_v1, PGD-10: smallest ε that flips a caught defect)", "",
         md_table(pt_tab, list(pt_tab.columns)), "",
         "## Attack configuration", "", "```yaml", cfg.strip(), "```", ""]
    concl = ROOT / "reports/phase3_conclusion.md"
    L += [concl.read_text() if concl.exists() else "## Conclusion\n\n_Not written yet._", ""]
    (ROOT / "reports/phase3.md").write_text("\n".join(L))
    print(tab.to_string()); print(pt_tab.to_string())
    print(gm.describe().round(3).to_string())


if __name__ == "__main__":
    main()
