"""GAN sensitivity analysis report (validation only): strict synthetic data vs the original.

python -m src.sens_gan_report  -> reports/sens_gan.md (tables from results/ only; conclusion from reports/sens_gan_conclusion.md)
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.utils import ROOT


def ms(x):
    return f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}"


def prauc(run):
    v = pd.read_csv(ROOT / run / "val_scores.csv")
    return average_precision_score(v.y, v.score)


def md(df):
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)])


def attacked(path, fam):
    """Per seed: recall, false-reject rate and PR-AUC, clean and under PGD-10 (frozen validation threshold)."""
    df = pd.read_csv(ROOT / path); df = df[(df.family == fam) & df.attack.isin(["clean", "pgd10"])]
    df["fail"] = df.score >= df.threshold
    rows = []
    for (t, a, e), g in df.groupby(["target", "attack", "eps255"]):
        rows.append({"seed": t.rsplit("_s", 1)[1], "eps": e, "recall": g[g.y == 1].fail.mean(),
                     "frr": g[g.y == 0].fail.mean(), "pr_auc": average_precision_score(g.y, g.score)})
    return pd.DataFrame(rows)


def main():
    clean = []
    for L in (25, 50, 100):
        r = {"Level": f"{L}%"}
        for name, d in (("G0", f"results/phase2/G0_L{L}"), ("G1", f"results/phase2/G1_L{L}"),
                        ("G2 (original GAN)", f"results/phase2/G2_L{L}"), ("G2s (strict GAN)", f"results/sens_gan/G2s_L{L}")):
            r[name] = ms([prauc(f"{d}/seed{s}") for s in range(3)])
        clean.append(r)
    clean = pd.DataFrame(clean)
    d25 = np.array([prauc(f"results/sens_gan/G2s_L25/seed{s}") - prauc(f"results/phase2/G1_L25/seed{s}") for s in range(3)])

    fams = {"P4+GAN (original)": ("results/phase4/attacks/scores.csv", "P4G"),
            "P4+GAN strict": ("results/sens_gan/attacks/scores.csv", "P4Gs"),
            "P4_aug (control)": ("results/phase4/attacks/scores.csv", "P4aug")}
    summ, per_seed = [], []
    for name, (p, f) in fams.items():
        a = attacked(p, f)
        row = {"Family": name}
        for e in (0, 1, 2, 4, 8):
            g = a[a.eps == e]
            row["clean recall" if e == 0 else f"PGD ε={e}"] = ms(g.recall)
        row["false rejects, PGD ε=2"] = ms(a[a.eps == 2].frr)
        summ.append(row)
        if name != "P4_aug (control)":
            for s, g in a[a.eps.isin([0, 2, 4])].groupby("seed"):
                c, a2, a4 = (g[g.eps == e].iloc[0] for e in (0, 2, 4))
                per_seed.append({"Family": name, "Seed": s, "Clean recall / FRR / PR-AUC": f"{c.recall:.2f} / {c.frr:.2f} / {c.pr_auc:.2f}",
                                 "PGD ε=2 recall / FRR / PR-AUC": f"{a2.recall:.2f} / {a2.frr:.2f} / {a2.pr_auc:.2f}",
                                 "PGD ε=4 recall / FRR / PR-AUC": f"{a4.recall:.2f} / {a4.frr:.2f} / {a4.pr_auc:.2f}"})
    cpr = pd.DataFrame([{"Family": n, "Clean PR-AUC": ms([prauc(f"{d}/seed{s}") for s in range(3)])}
                        for n, d in (("P4+GAN (original)", "results/phase4/P4_GAN"), ("P4+GAN strict", "results/sens_gan/P4_GANs"),
                                     ("P4_aug (control)", "results/phase4/P4_aug"))])
    audits = pd.DataFrame([{"Level": f"{L}%", **{k: json.loads((ROOT / f"results/phase2/gan_L{L}_strict/audit.json").read_text())[k]
                            for k in ("kept", "removed_by_visibility", "kept_strict", "pass_memorization_check")}} for L in (25, 50, 100)])

    pre = (ROOT / "reports/sens_gan_preregistration.md").read_text()
    L = [pre.replace("# GAN sensitivity analysis (strict synthetic data): protocol", "# GAN sensitivity analysis (strict synthetic data)\n\n## Protocol"), "",
         "## Strict GAN audit", "", md(audits), "",
         "Visual check of the strict samples and composites: `results/phase2/gan_L*_strict/review_gen_*.png`, `composites.png`.", "",
         "## S1 — clean accuracy (validation PR-AUC, 3 seeds)", "", md(clean), "",
         f"G2s − G1 at 25% per seed: {', '.join(f'{x:+.3f}' for x in d25)} (mean {d25.mean():+.3f} ± {d25.std(ddof=1):.3f}).", "",
         "## S2 — robustness (validation, PGD-10, full resolution, uint8, frozen thresholds)", "",
         "Recall on defective boards (mean ± std over 3 seeds):", "", md(pd.DataFrame(summ)), "",
         "Clean PR-AUC:", "", md(cpr), "",
         "Per seed (recall / false-reject rate / PR-AUC). A model that rejects every board under attack has high recall but "
         "FRR ≈ 1 and PR-AUC near the 0.10 base rate, so recall alone can overstate robustness:", "", md(pd.DataFrame(per_seed)), ""]
    c = ROOT / "reports/sens_gan_conclusion.md"
    L += [c.read_text() if c.exists() else "## Conclusion\n\n_Not written yet._", ""]
    (ROOT / "reports/sens_gan.md").write_text("\n".join(L))
    print(md(clean)); print(md(pd.DataFrame(summ))); print(md(pd.DataFrame(per_seed)))


if __name__ == "__main__":
    main()
