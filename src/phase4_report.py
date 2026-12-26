"""Phase 4 report: four-way table, corruptions, selection, calibration, adaptive attack, model card.

python -m src.phase4_report select            -> prints the selected family/seed (pre-registered rule)
python -m src.phase4_report report [--freeze] -> reports/phase4.md, reports/model_card.md, models/registry/robust_v1/
"""
import argparse
import hashlib
import json
import shutil
import stat

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.phase1_report import md_table
from src.utils import ROOT

FAMS = {"P1": ("Baseline CNN (P1)", "results/phase1/r18_full"), "P2": ("GAN-augmented CNN (P2)", "results/phase2/G2_L100"),
        "P4": ("Defended CNN (P4, PGD-AT)", "results/phase4/P4"), "P4G": ("Defended + GAN (P4+GAN)", "results/phase4/P4_GAN"),
        "Caug": ("Corruption-aug CNN (C-aug)", "results/phase4/Caug"),
        "P4aug": ("P4 + ordinary aug (amendment, control)", "results/phase4/P4_aug"),
        "P4WG": ("P4+GAN warm-start from P1 (amendment)", "results/phase4/P4W_GAN")}
FIG = ROOT / "reports/figures"
# Amendment 3 (post hoc, disclosed): the pre-registered rule picks the undefended P1 because no defended family
# reaches mean clean recall >= 0.95. Shipping an undefended model as "robust_v1" would mislead, so the deployed
# model is the best-robust family's median seed, same seed rule as pre-registered. None = follow the rule.
DEPLOY_OVERRIDE = "P4G"


def attack_metrics():
    df = pd.concat([pd.read_csv(ROOT / "results/phase3/scores.csv"), pd.read_csv(ROOT / "results/phase4/attacks/scores.csv")])
    out = []
    for (t, f, a, e), g in df.groupby(["target", "family", "attack", "eps255"]):
        d, n = g[g.y == 1], g[g.y == 0]
        out.append({"family": f, "seed": int(t.rsplit("_s", 1)[1]), "attack": a, "eps": e,
                    "recall": float((d.score >= d.threshold).mean()), "frr": float((n.score >= n.threshold).mean())})
    return pd.DataFrame(out)


def clean_metrics():
    rows = []
    for f, (_, base) in FAMS.items():
        for s in range(3):
            m = json.loads((ROOT / f"{base}/seed{s}/metrics.json").read_text())
            rows.append({"family": f, "seed": s, "pr_auc": m["pr_auc"], "auroc": m["auroc"], "cost": m["cost_per_image"],
                         "ms": m["ops"]["infer_ms_per_image"], "train_s": m["ops"]["train_time_s"]})
    return pd.DataFrame(rows)


def corruption_metrics():
    df = pd.read_csv(ROOT / "results/phase4/corruptions.csv")
    out = []
    for (f, s, c), g in df.groupby(["family", "seed", "corruption"]):
        d, n = g[g.y == 1], g[g.y == 0]
        out.append({"family": f, "seed": s, "corruption": c, "recall": float((d.score >= d.threshold).mean()),
                    "frr": float((n.score >= n.threshold).mean())})
    return pd.DataFrame(out)


def ms(x):
    x = np.asarray(x, float)
    return f"{x.mean():.2f} ± {x.std():.2f}"


def select(A, C):
    """Pre-registered rule: eligible clean recall >= 0.95; speed ties (same arch); max mean PGD-10 recall over
    eps 1,2,4; tie -> lower clean cost. Returns (family, seed of median clean PR-AUC, table)."""
    rows = []
    for f in FAMS:
        clean_rec = A[(A.family == f) & (A.attack == "clean")].recall.mean()
        rob = A[(A.family == f) & (A.attack == "pgd10") & (A.eps.isin([1, 2, 4]))].recall.mean()
        rows.append({"family": f, "clean_recall": clean_rec, "eligible": clean_rec >= 0.95, "robust_recall_pgd_1_2_4": rob,
                     "clean_cost": C[C.family == f].cost.mean()})
    t = pd.DataFrame(rows)
    best = t[t.eligible].sort_values(["robust_recall_pgd_1_2_4", "clean_cost"], ascending=[False, True]).iloc[0].family
    pr = C[C.family == best].sort_values("pr_auc").seed.tolist()
    return best, int(pr[1]), t


def freeze(fam, seed):
    src = ROOT / f"{FAMS[fam][1]}/seed{seed}"
    dst = ROOT / "models/registry/robust_v1"
    if dst.exists():
        raise SystemExit("robust_v1 already frozen; it must never be modified.")
    cal = json.loads((ROOT / "results/phase4/calibration.json").read_text())
    assert cal["run_dir"] == str(src.relative_to(ROOT)), "calibration was fitted on a different model"
    dst.mkdir(parents=True)
    shutil.copy(src / "model.pt", dst / "model.pt")
    shutil.copy(ROOT / "configs/preprocess.yaml", dst / "preprocess.yaml")
    m = json.loads((src / "metrics.json").read_text())
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    card = {"version": "robust_v1", "arch": cfg["arch"], "family": fam, "source_run": str(src.relative_to(ROOT)), "seed": seed,
            "threshold": m["threshold"], "threshold_rule": "min 5*FN + 1*FP on pcb1 validation (uncalibrated score)",
            "temperature": cal["temperature"], "refer_band": {"t_low": cal["refer_band"]["t_low"], "t_high": cal["refer_band"]["t_high"]},
            "refer_rule": "on calibrated probability: PASS if p < t_low, FAIL if p >= t_high, else REFER; "
                          "min 5*FN + 1*FP + 0.25*REFER on pcb1 validation",
            "products": ["pcb1"], "pixel_scale": [0, 1], "input": "RGB image, any size; resized to 384x384 INTER_AREA",
            "sha256_model": hashlib.sha256((dst / "model.pt").read_bytes()).hexdigest()}
    (dst / "model.json").write_text(json.dumps(card, indent=2))
    (dst / "train_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (dst / "metrics.json").write_text(json.dumps({k: v for k, v in m.items() if k != "history"}, indent=2))
    for f in dst.iterdir():
        f.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return card


def curves(A):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for k, (metric, title) in enumerate((("recall", "Recall on attacked defective boards (PGD-10)"),
                                         ("frr", "False-reject rate on attacked good boards (PGD-10)"))):
        for i, f in enumerate(FAMS):
            xs, ys, es = [], [], []
            for e in (0, 1, 2, 4, 8):
                g = A[(A.family == f) & ((A.attack == "pgd10") & (A.eps == e) | (A.attack == "clean") & (e == 0))]
                xs.append(e); ys.append(g[metric].mean()); es.append(g[metric].std())
            ax[k].errorbar(xs, ys, yerr=es, marker="o", capsize=2, label=FAMS[f][0], color=f"C{i}")
        ax[k].set_title(title); ax[k].set_xticks([0, 1, 2, 4, 8]); ax[k].set_xlabel("ε (×1/255, full resolution, uint8)")
        ax[k].set_ylim(-0.03, 1.03); ax[k].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "phase4_robustness.png", dpi=90); plt.close(fig)


def report(do_freeze):
    A, C, K = attack_metrics(), clean_metrics(), corruption_metrics()
    rule_fam, rule_seed, sel = select(A, C)
    fam, seed = rule_fam, rule_seed
    if DEPLOY_OVERRIDE:
        fam = DEPLOY_OVERRIDE
        seed = int(C[C.family == fam].sort_values("pr_auc").seed.tolist()[1])
    card = freeze(fam, seed) if do_freeze else json.loads((ROOT / "models/registry/robust_v1/model.json").read_text())
    curves(A)

    def a(f, att, e, m="recall"):
        return ms(A[(A.family == f) & (A.attack == att) & (A.eps == e)][m])

    four = []
    for f in FAMS:
        kc = K[(K.family == f) & (K.corruption != "clean")].groupby("seed")
        four.append({"Model": FAMS[f][0], "Clean recall": a(f, "clean", 0), "Clean false-reject": a(f, "clean", 0, "frr"),
                     "Clean PR-AUC": ms(C[C.family == f].pr_auc),
                     "Corrupted recall (mean of 5)": ms(kc.recall.mean()), "Corrupted false-reject": ms(kc.frr.mean()),
                     "PGD ε=1": a(f, "pgd10", 1), "PGD ε=2": a(f, "pgd10", 2), "PGD ε=4": a(f, "pgd10", 4),
                     "PGD ε=8": a(f, "pgd10", 8), "PGD-50 ε=4": a(f, "pgd50", 4),
                     "Transfer ε=4 (same arch)": a(f, "transfer_same_arch", 4), "PGD ε=2 false-reject": a(f, "pgd10", 2, "frr")})
    four = pd.DataFrame(four)
    corr = K.groupby(["family", "corruption"]).agg(recall=("recall", "mean"), frr=("frr", "mean")).reset_index()
    ct = corr.pivot(index="family", columns="corruption", values="recall").reindex(list(FAMS)).round(2)
    ct.insert(0, "Model", [FAMS[f][0] for f in ct.index])
    cf = corr.pivot(index="family", columns="corruption", values="frr").reindex(list(FAMS)).round(2)
    cf.insert(0, "Model", [FAMS[f][0] for f in cf.index])
    regress = []
    for f in [k for k in FAMS if k != "P1"]:
        for name, val in (("clean PR-AUC", C[C.family == f].pr_auc.mean() - C[C.family == "P1"].pr_auc.mean()),
                          ("clean false-reject", A[(A.family == f) & (A.attack == "clean")].frr.mean() - A[(A.family == "P1") & (A.attack == "clean")].frr.mean()),
                          ("clean recall", A[(A.family == f) & (A.attack == "clean")].recall.mean() - A[(A.family == "P1") & (A.attack == "clean")].recall.mean())):
            regress.append({"Model": FAMS[f][0], "Metric": name, "Δ vs P1": f"{val:+.3f}",
                            "Regression?": "yes" if (val < -0.005 if name != "clean false-reject" else val > 0.005) else "no"})
        for c in [k for k in EVAL_NAMES()]:
            d = corr[(corr.family == f) & (corr.corruption == c)].recall.mean() - corr[(corr.family == "P1") & (corr.corruption == c)].recall.mean()
            if d < -0.005:
                regress.append({"Model": FAMS[f][0], "Metric": f"recall under {c}", "Δ vs P1": f"{d:+.3f}", "Regression?": "yes"})
    rg = pd.DataFrame(regress)
    cal = json.loads((ROOT / "results/phase4/calibration.json").read_text())
    adv = json.loads((ROOT / "results/phase4/adaptive.json").read_text())
    at = pd.DataFrame([{"Attack": k, **v} for k, v in adv["attacks"].items()]).fillna("-")
    sel_t = sel.assign(clean_recall=sel.clean_recall.round(3), robust_recall_pgd_1_2_4=sel.robust_recall_pgd_1_2_4.round(3),
                       clean_cost=sel.clean_cost.round(4))
    sel_t.insert(0, "Model", [FAMS[f][0] for f in sel_t.family])
    pre = (ROOT / "reports/phase4_preregistration.md").read_text()
    L = [pre.replace("# Phase 4 hypothesis and protocol", "# Phase 4 — Defense & robust retraining (pcb1)\n\n## Hypothesis and protocol"), "",
         "## Four-way comparison (+ corruption-aug model), pcb1 validation, 3 seeds, mean ± std", "",
         "Clean / attacked recall and false-reject are measured on the real service path (full-resolution uint8 → OpenCV "
         "resize → model), attacks as in Phase 3. Attacked columns = recall on attacked defective boards.", "",
         md_table(four, list(four.columns)), "", "![robustness](figures/phase4_robustness.png)", "",
         "## Corruptions (full resolution, before preprocessing; mean over 3 seeds)", "", "**Recall on defective boards**", "",
         md_table(ct, list(ct.columns)), "", "**False-reject rate on good boards**", "", md_table(cf, list(cf.columns)), "",
         "## Clean-performance cost and every regression (vs P1)", "", md_table(rg, list(rg.columns)), "",
         "## Selection (pre-registered rule)", "", md_table(sel_t.drop(columns=["family"]), ["Model", "clean_recall", "eligible",
                                                                                             "robust_recall_pgd_1_2_4", "clean_cost"]), "",
         f"Pre-registered rule selects: **{FAMS[rule_fam][0]}**, seed {rule_seed}.", "",
         (f"**Deployed instead (Amendment 3, post hoc):** **{FAMS[fam][0]}**, seed {seed} (median clean PR-AUC of the family) → "
          f"`models/registry/robust_v1/` (SHA-256 `{card['sha256_model'][:16]}…`). See the conclusion for why and what it costs."
          if fam != rule_fam else f"Deployed: rule choice → `models/registry/robust_v1/` (SHA-256 `{card['sha256_model'][:16]}…`)."), "",
         "## Calibration and REFER band (robust_v1)", "",
         f"Temperature T = {cal['temperature']:.3f}; NLL {cal['nll_before']:.4f} → {cal['nll_after']:.4f}; "
         f"ECE {cal['ece_before']:.4f} → {cal['ece_after']:.4f}. REFER band on calibrated probability: "
         f"[{cal['refer_band']['t_low']:.3f}, {cal['refer_band']['t_high']:.3f}); on validation: "
         f"{cal['refer_band']['fn']} missed defects, {cal['refer_band']['fp']} false rejects, {cal['refer_band']['refer']} referred "
         f"(cost {cal['refer_band']['cost_per_image']:.4f}/image).", "", "![calibration](figures/phase4_calibration.png)", "",
         "## Adaptive attack against robust_v1 (21 defective validation boards; final decision counts)", "",
         "PGD-100 × 5 random restarts with a margin loss aimed at the **PASS** decision (below the REFER band), "
         "full resolution, uint8, real service path; and the gradient-free Square Attack (1000 queries), with the undefended "
         "baseline_v1 under the same Square budget as a reference.", "", md_table(at, list(at.columns)), "",
         "## Hardening review", "",
         "| Check | Status | Evidence |", "|---|---|---|",
         "| One preprocessing function for training cache, attacks and service | ✅ | `src/data/cache.preprocess`; `tests/test_hardening.py` (cache == service preprocessing) |",
         "| Attack gradients go through the real resize | ✅ | exact INTER_AREA as linear maps; ≤1 grey level vs OpenCV (test) |",
         "| Pixel scale [0, 1] enforced; 0–255 input rejected | ✅ | `Detector.predict` assertion; `tests/test_interface.py` |",
         "| Normalization inside the model (attack surface = [0, 1] pixels) | ✅ | `Normalize` first layer in `src/models/nets.py` |",
         "| Attacked images are valid 8-bit files, budget kept after rounding | ✅ | assertion in `src/attacks/run.py`; test |",
         "| Same threshold / REFER band in evaluation and service | ✅ | both read `models/registry/<version>/model.json` |",
         "| Robustness not measured with the attack used for training only | ✅ | PGD-50, ε=8, transfer, adaptive margin PGD, Square |", ""]
    concl = ROOT / "reports/phase4_conclusion.md"
    L += [concl.read_text() if concl.exists() else "## Conclusion\n\n_Not written yet._", ""]
    (ROOT / "reports/phase4.md").write_text("\n".join(L))
    model_card(card, four, cal, adv, fam)
    print(four.to_string()); print(sel_t.to_string()); print(rg.to_string()); print(at.to_string())


def EVAL_NAMES():
    from src.defense.corruptions import EVAL
    return list(EVAL)


def test_section():
    """Step 9 result for the deployed model (only once the one-time test run exists)."""
    f = ROOT / "results/test/robust_v1_decisions.csv"
    if not f.exists():
        return []
    d = pd.read_csv(f); c = pd.crosstab(d.y, d.verdict).reindex(index=[0, 1], columns=["PASS", "REFER", "FAIL"], fill_value=0)
    return ["## Test set (Step 9, run once; pcb1 test: 220 images, 21 defective)",
            f"- Defective boards: {c.loc[1, 'PASS']} PASS, {c.loc[1, 'REFER']} REFER, {c.loc[1, 'FAIL']} FAIL.",
            f"- Good boards: {c.loc[0, 'PASS']} PASS, {c.loc[0, 'REFER']} REFER, {c.loc[0, 'FAIL']} FAIL "
            f"({(d.verdict == 'REFER').mean():.0%} of all boards referred).",
            "- Full test results (PGD, corruptions, product shift): `reports/final_test.md`.", ""]


def model_card(card, four, cal, adv, fam):
    r = four[four.Model == FAMS[fam][0]].iloc[0]
    b = four[four.Model == FAMS["P1"][0]].iloc[0]
    L = ["# Model card — VisionGuard robust_v1", "",
         "| Field | Value |", "|---|---|",
         f"| Version | `robust_v1` (`models/registry/robust_v1/`, SHA-256 `{card['sha256_model']}`) |",
         f"| Model | ResNet-18 (ImageNet-pretrained), fully fine-tuned with PGD adversarial training (ε = 4/255, PGD-7), "
         f"{FAMS[fam][0]}, seed {card['seed']} |",
         "| Task | Binary image-level PCB inspection: defective vs normal, + Grad-CAM heatmap (approximate, not a defect mask) |",
         "| Supported product | **VisA pcb1 only** (HC-SR04 ultrasonic sensor board, fixed camera, fixed lighting, 0°/180° pose) |",
         "| Not supported | Other boards, other cameras/lighting/resolutions, other defect types, physical attacks |",
         "| Input | RGB image, any size → 384×384 (cv2.INTER_AREA), pixels in [0, 1], ImageNet normalization inside the model |",
         f"| Decision | calibrated p = sigmoid(logit / {card['temperature']:.3f}); PASS if p < {card['refer_band']['t_low']:.3f}, "
         f"FAIL if p ≥ {card['refer_band']['t_high']:.3f}, else REFER to a human |",
         f"| Raw threshold (no REFER) | {card['threshold']:.4f} on the uncalibrated score (cost rule 5·FN + 1·FP) |", "",
         "## Training data provenance",
         "VisA pcb1 (Amazon, CC BY 4.0, archive SHA-256 in `reports/provenance.md`), our split seed 0, train split only "
         "(667 images, 58 defective). ImageNet-pretrained initialisation (licence caveat: `reports/licenses.md`). "
         "No synthetic (GAN) data in this model unless stated in the family name above.", "",
         "## Metrics (pcb1 validation; mean ± std over 3 training seeds of the family; test set reported in Step 9)", "",
         "| Condition | robust_v1 family | Undefended baseline (P1) |", "|---|---|---|",
         f"| Clean recall | {r['Clean recall']} | {b['Clean recall']} |",
         f"| Clean false-reject rate | {r['Clean false-reject']} | {b['Clean false-reject']} |",
         f"| Clean PR-AUC | {r['Clean PR-AUC']} | {b['Clean PR-AUC']} |",
         f"| Corrupted recall (5 corruptions) | {r['Corrupted recall (mean of 5)']} | {b['Corrupted recall (mean of 5)']} |",
         f"| PGD-10 recall ε=1/255 | {r['PGD ε=1']} | {b['PGD ε=1']} |",
         f"| PGD-10 recall ε=2/255 | {r['PGD ε=2']} | {b['PGD ε=2']} |",
         f"| PGD-10 recall ε=4/255 | {r['PGD ε=4']} | {b['PGD ε=4']} |",
         f"| PGD-10 recall ε=8/255 | {r['PGD ε=8']} | {b['PGD ε=8']} |",
         f"| Transfer recall ε=4/255 (same-arch surrogate) | {r['Transfer ε=4 (same arch)']} | {b['Transfer ε=4 (same arch)']} |", "",
         "Adaptive attack on robust_v1 itself (decision counts out of 21 defective boards): see `reports/phase4.md`.", "",
         *test_section(),
         "## Attack budgets and threat model",
         "Digital L∞ perturbations of the uploaded full-resolution image, ε ∈ {1, 2, 4, 8}/255 on the [0, 1] scale, "
         "rounded to uint8; white-box, transfer and adaptive attacks (`reports/threat_model.md`). "
         "**No claim of physical-world robustness.**", "",
         "## Calibration",
         f"Temperature scaling on clean validation: ECE {cal['ece_before']:.4f} → {cal['ece_after']:.4f}. Calibration is "
         "about honest confidence on clean data, not about attacks.", "",
         "## Known failure modes",
         "- Larger perturbations break it (see ε = 8/255 column); robustness is bounded, not absolute.",
         "- One-sided robustness: attacks rarely hide a defect, but they *can* force false rejects of good boards "
         "(family PGD false-reject rate ≈ 0.7 at ε = 4/255, 1.0 at 8/255; **robust_v1 itself: 0.97 already at ε = 2/255**) "
         "and push defective boards into REFER. It fails safe (nothing defective passes) but an attacker can stop the line "
         "(`reports/sens_gan.md`).",
         "- Not corruption-robust: Gaussian blur (σ = 3 px) makes it reject almost every good board.",
         "- About 23% of validation boards fall in the REFER band, so a human review step is required.",
         "- Deployed by a disclosed post-hoc deviation from the pre-registered selection rule (Amendment 3, reports/phase4.md).",
         "- Clean-performance cost relative to the undefended baseline (see table).",
         "- Trained on one board type in a fixed setup: any change of product, camera, lighting or pose is out of "
         "distribution and needs new pilot data and re-validation (risk register).",
         "- ~21 defective validation images: every recall number has wide uncertainty (bootstrap CIs in phase reports).",
         "- Grad-CAM shows where the score came from, approximately; it is not a defect segmentation.", "",
         "## Intended use", "Decision support for a quality engineer, with REFER to a human for uncertain cases, an audit "
         "log and operator override (Step 6). Not for autonomous rejection without human review."]
    (ROOT / "reports/model_card.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["select", "report"])
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args()
    if a.what == "select":
        f, s, t = select(attack_metrics(), clean_metrics()); print(t.to_string()); print("SELECTED", f, s, FAMS[f][1] + f"/seed{s}")
    else:
        report(a.freeze)
