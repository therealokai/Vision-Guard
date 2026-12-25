"""Step 8 (BONUS): repeat the key experiments on pcb2, pcb3, pcb4.

python -m src.step8 run      # all stages, all three subsets (~1.5-2 h on an RTX 5060)
python -m src.step8 report   # reports/extra_subsets.md
Per subset: Phase 1 baseline (ResNet-18 full FT, 3 seeds); Phase 2 at 25% data (G0/G1/G2, 3 seeds, one GAN);
Phase 4 PGD adversarial training (1 seed — compute limit); Phase 3-style PGD-10 attacks on baseline (3 seeds) and P4.
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.phase1_report import md_table
from src.utils import ROOT, load_config

SUBSETS = ["pcb2", "pcb3", "pcb4"]
PRE = """# Step 8 (BONUS) — key experiments on all four VisA PCB subsets

## Hypothesis (written 2026-12-25, before any pcb2–pcb4 model was trained)
**Disclosure:** all pcb1 results (Phases 1–4) were known. No pcb2–pcb4 result had been seen.

**H8.** The pcb1 conclusions replicate on pcb2, pcb3 and pcb4: (a) the ResNet-18 full fine-tune baseline
reaches validation PR-AUC ≥ 0.95; (b) at 25% of training defects, GAN augmentation (G2) does not beat
ordinary augmentation (G1) by more than one seed std; (c) white-box PGD-10 at ε = 1/255 drives baseline recall
to ≤ 0.10; (d) PGD adversarial training raises PGD-10 recall at ε = 2/255 well above the baseline.
Each part is judged per subset; pcb4 has different defect types (extra, dirt, damage, wrong place, burnt),
so (a)–(b) are the strongest test there.

**Protocol.** Identical code, hyper-parameters, split rule (seed 0, 60/20/20, near-duplicate linking) and
attack settings as pcb1. Phase 4 uses one seed per subset (compute limit, stated). Validation only.
"""


def base_cfg(path, **kw):
    c = load_config(ROOT / path); c.update(kw); return c


def run_subset(s):
    from src.data.cache import build
    from src.gan.build import build as gan_build
    from src.train import run
    from src.attacks.run import main as attack
    build(s)
    for seed in range(3):
        run(base_cfg("configs/phase1/r18_full.yaml", experiment=f"extra/{s}/phase1", subset=s), seed)
    print(s, "phase1 done", flush=True)
    gan_build(s, 25)
    for seed in range(3):
        for arm in ("G0", "G1", "G2"):
            c = base_cfg(f"configs/phase2/{arm}_L25.yaml", experiment=f"extra/{s}/phase2", subset=s,
                         train_defect_ids=f"splits/{s}_train_defect_25.txt")
            if arm == "G2":
                c["synthetic"] = f"data/synth/{s}_L25.npz"
            run(c, seed)
    print(s, "phase2 done", flush=True)
    run(base_cfg("configs/phase4/P4.yaml", experiment=f"extra/{s}/phase4", subset=s), 0)
    print(s, "phase4 done", flush=True)
    targets = {**{f"P1_s{k}": f"results/extra/{s}/phase1/r18_full/seed{k}" for k in range(3)}, "P4_s0": f"results/extra/{s}/phase4/P4/seed0"}
    attack(targets, f"results/extra/{s}/attacks", subset=s, quick=True)
    print(s, "attacks done", flush=True)


def metrics(path):
    return json.loads((ROOT / path / "metrics.json").read_text())


def ms(v):
    v = np.asarray(v, float); return f"{v.mean():.3f} ± {v.std():.3f}"


def report():
    rows, p2, att = [], [], []
    for s in ["pcb1"] + SUBSETS:
        b = "results/phase1/r18_full" if s == "pcb1" else f"results/extra/{s}/phase1/r18_full"
        R = [metrics(f"{b}/seed{k}") for k in range(3)]
        inv = pd.read_csv(ROOT / f"data/index_{s}.csv")
        rows.append({"Subset": s, "Defect types": ", ".join(sorted({t for l in inv.label if l != "normal" for t in l.split(",")})),
                     "Val defects": int(sum(1 for i in (ROOT / f"splits/{s}_val.txt").read_text().split() if "/Anomaly/" in i)),
                     "Recall": ms([r["recall"] for r in R]), "False-reject": ms([r["false_reject_rate"] for r in R]),
                     "AUROC": ms([r["auroc"] for r in R]), "PR-AUC": ms([r["pr_auc"] for r in R])})
        g = {}
        for arm in ("G0", "G1", "G2"):
            pth = f"results/phase2/{arm}_L25" if s == "pcb1" else f"results/extra/{s}/phase2/{arm}_L25"
            g[arm] = np.array([metrics(f"{pth}/seed{k}")["pr_auc"] for k in range(3)])
        p2.append({"Subset": s, "G0 PR-AUC": ms(g["G0"]), "G1 PR-AUC": ms(g["G1"]), "G2 PR-AUC": ms(g["G2"]),
                   "G2 − G1 (paired)": ms(g["G2"] - g["G1"]), "G2 − G0 (paired)": ms(g["G2"] - g["G0"])})
        sc = pd.read_csv(ROOT / ("results/phase3/scores.csv" if s == "pcb1" else f"results/extra/{s}/attacks/scores.csv"))
        if s == "pcb1":
            sc = pd.concat([sc[sc.family == "P1"], pd.read_csv(ROOT / "results/phase4/attacks/scores.csv").query("target == 'P4_s0'")])
        r = {"Subset": s}
        for fam in ("P1", "P4"):
            for e in (0, 1, 2, 4):
                q = sc[(sc.family == fam) & (sc.y == 1) & ((sc.attack == "clean") if e == 0 else ((sc.attack == "pgd10") & (sc.eps255 == e)))]
                rec = q.groupby("target").apply(lambda d: (d.score >= d.threshold).mean(), include_groups=False)
                r[f"{fam} {'clean' if e == 0 else f'ε={e}'}"] = ms(rec.values) if fam == "P1" else f"{rec.mean():.3f}"
        att.append(r)
    t1, t2, t3 = pd.DataFrame(rows), pd.DataFrame(p2), pd.DataFrame(att)
    L = [PRE, "## Phase 1 baseline (ResNet-18 full FT, validation, 3 seeds)", "", md_table(t1, list(t1.columns)), "",
         "## Phase 2 at 25% of training defects (validation PR-AUC, 3 seeds; one GAN per subset)", "", md_table(t2, list(t2.columns)), "",
         "## Attacks: recall on defective boards under PGD-10 (full resolution, uint8, real service path)", "",
         "P1 = undefended baseline (mean ± std over 3 seeds); P4 = PGD adversarial training (1 seed).", "",
         md_table(t3, list(t3.columns)), ""]
    c = ROOT / "reports/extra_subsets_conclusion.md"
    L += [c.read_text() if c.exists() else "## Conclusion\n\n_Not written yet._", ""]
    (ROOT / "reports/extra_subsets.md").write_text("\n".join(L))
    print(t1.to_string()); print(t2.to_string()); print(t3.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "report"])
    a = ap.parse_args()
    if a.what == "run":
        for s in SUBSETS:
            run_subset(s)
    else:
        report()
