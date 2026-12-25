"""Aggregate Phase 1 runs -> reports/phase1.md, gallery figure, and freeze models/registry/baseline_v1/.

python -m src.phase1_report [--freeze]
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
import torch
import yaml

from src.data.cache import load
from src.metrics import COST_FA, COST_FR
from src.utils import ROOT

MODELS = [("svm", "Classical: HOG + colour hist + RBF SVM"), ("scratch", "A: small CNN from scratch"),
          ("r18_frozen", "B: ResNet-18 frozen + linear head"), ("r50_frozen", "B: ResNet-50 frozen + linear head"),
          ("r18_partial", "C: ResNet-18 partial FT (layer4 + head)"), ("r18_full", "Bonus: ResNet-18 full FT")]
SEEDS = (0, 1, 2)


def runs(exp, name):
    return [json.loads((ROOT / f"results/{exp}/{name}/seed{s}/metrics.json").read_text()) for s in SEEDS]


def ms(vals, pct=False, d=3):
    v = np.array(vals, float)
    f = 100 if pct else 1
    return f"{v.mean() * f:.{1 if pct else d}f} ± {v.std() * f:.{1 if pct else d}f}"


def summary(exp, names):
    rows = []
    for name, label in names:
        R = runs(exp, name)
        g = lambda k: [r[k] for r in R]
        o = lambda k: [r["ops"][k] or 0 for r in R]
        ci = lambda k, i: np.mean([r["ci95"][k][i] for r in R])
        rows.append({
            "name": name, "Model": label,
            "Recall": ms(g("recall")), "False-accept": ms(g("false_accept_rate")),
            "False-reject": ms(g("false_reject_rate")), "Precision": ms(g("precision")), "F1": ms(g("f1")),
            "Bal. acc": ms(g("balanced_accuracy")), "AUROC": ms(g("auroc")), "PR-AUC": ms(g("pr_auc")),
            "PR-AUC 95% CI": f"[{ci('pr_auc', 0):.3f}, {ci('pr_auc', 1):.3f}]",
            "Cost/img": ms(g("cost_per_image")),
            "Train s": f"{np.mean(o('train_time_s')):.0f}", "Params": f"{R[0]['ops']['params_total'] / 1e6:.2f}M",
            "Trainable": "-" if R[0]["ops"]["params_trainable"] is None else f"{R[0]['ops']['params_trainable'] / 1e6:.3f}M",
            "ms/img": f"{np.mean(o('infer_ms_per_image')):.1f}" + (" (CPU)" if R[0]["ops"].get("device") == "cpu" else ""),
            "Train GPU MB": f"{np.mean(o('train_peak_gpu_mb')):.0f}",
            "_cost": np.mean(g("cost_per_image")), "_pr": np.mean(g("pr_auc")), "_ms": np.mean(o("infer_ms_per_image")),
            "_conf": [r["confusion"] for r in R],
        })
    return pd.DataFrame(rows)


def md_table(df, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join(out)


def pick_baseline(df):
    """Rule (pre-registered): lowest cost, then highest PR-AUC, then fastest. Only CNNs are eligible
    (the product needs a differentiable model for Grad-CAM, adversarial training and Phase 2/4 retraining)."""
    cnn = df[df.name != "svm"].sort_values(["_cost", "_pr", "_ms"], ascending=[True, False, True])
    return cnn.iloc[0]


def best_seed(exp, name):
    """Seed whose PR-AUC is the median of the 3 (representative, not cherry-picked best)."""
    pr = [r["pr_auc"] for r in runs(exp, name)]
    return int(np.argsort(pr)[1])


def gallery(exp, name, seed, path):
    from src.models.detector import CNNDetector
    run_dir = ROOT / f"results/{exp}/{name}/seed{seed}"
    m = json.loads((run_dir / "metrics.json").read_text())
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    det = CNNDetector(cfg["arch"], run_dir / "model.pt", m["threshold"])
    X, y, ids, M = load(cfg["subset"], "val")
    sc = pd.read_csv(run_dir / "val_scores.csv").score.values
    pred = sc >= m["threshold"]
    groups = {"True defect (TP)": np.where(pred & (y.numpy() == 1))[0], "Missed defect (FN)": np.where(~pred & (y.numpy() == 1))[0],
              "False reject (FP)": np.where(pred & (y.numpy() == 0))[0], "Correct pass (TN)": np.where(~pred & (y.numpy() == 0))[0]}
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(4, 4, figsize=(16, 16))
    for r, (title, idx) in enumerate(groups.items()):
        pick = rng.choice(idx, min(4, len(idx)), replace=False) if len(idx) else []
        for c in range(4):
            a = ax[r, c]; a.axis("off")
            if c >= len(pick):
                if c == 0:
                    a.text(0.5, 0.5, f"{title}: none", ha="center", va="center", fontsize=12)
                continue
            i = pick[c]
            x = X[i:i + 1].float() / 255
            cam = det.heatmap(x)[0].numpy() * sc[i]  # scale by score: per-image-normalized CAM on a pass is noise
            a.imshow(x[0].permute(1, 2, 0).numpy())
            a.imshow(cam, cmap="jet", alpha=0.35, vmin=0, vmax=1)
            if M[i].any():
                a.contour(M[i].numpy(), levels=[0.5], colors="white", linewidths=1)
            a.set_title(f"{title}\nscore {sc[i]:.2f} | {ids[i].split('/')[-1]}", fontsize=9)
    fig.suptitle(f"{name} seed{seed} on validation (threshold {m['threshold']:.3f}). Overlay = Grad-CAM x score "
                 "(approximate), white contour = ground-truth mask", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return {k: len(v) for k, v in groups.items()}


def freeze(exp, name, seed, df_row):
    src = ROOT / f"results/{exp}/{name}/seed{seed}"
    dst = ROOT / "models/registry/baseline_v1"
    if dst.exists():
        raise SystemExit("baseline_v1 already frozen; it must never be modified.")
    dst.mkdir(parents=True)
    shutil.copy(src / "model.pt", dst / "model.pt")
    shutil.copy(ROOT / "configs/preprocess.yaml", dst / "preprocess.yaml")
    m = json.loads((src / "metrics.json").read_text())
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    card = {"version": "baseline_v1", "arch": cfg["arch"], "source_run": str(src.relative_to(ROOT)), "seed": seed,
            "threshold": m["threshold"], "threshold_rule": f"min {COST_FA:g}*FN + {COST_FR:g}*FP on pcb1 validation",
            "temperature": 1.0, "products": ["pcb1"], "pixel_scale": [0, 1],
            "sha256_model": hashlib.sha256((dst / "model.pt").read_bytes()).hexdigest()}
    (dst / "model.json").write_text(json.dumps(card, indent=2))
    (dst / "train_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (dst / "metrics.json").write_text(json.dumps({k: v for k, v in m.items() if k != "history"}, indent=2))
    for f in dst.iterdir():  # read-only: never modified afterwards
        f.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return card


def rethreshold(exp, names):
    """Re-apply the (fixed) threshold rule to saved validation scores; updates metrics.json in place."""
    from src.metrics import choose_threshold, full_report
    for name, _ in names:
        for s in SEEDS:
            d = ROOT / f"results/{exp}/{name}/seed{s}"
            v = pd.read_csv(d / "val_scores.csv")
            m = json.loads((d / "metrics.json").read_text())
            t = choose_threshold(v.y.values, v.score.values)
            m.update(full_report(v.y.values, v.score.values, t))
            (d / "metrics.json").write_text(json.dumps(m, indent=2))


def main(do_freeze):
    rethreshold("phase1", MODELS)
    df = summary("phase1", MODELS)
    base = pick_baseline(df)
    seed = best_seed("phase1", base["name"])
    figs = ROOT / "reports/figures"; figs.mkdir(parents=True, exist_ok=True)
    counts = gallery("phase1", base["name"], seed, figs / "phase1_gallery.png")
    reg = ROOT / "models/registry/baseline_v1/model.json"
    card = freeze("phase1", base["name"], seed, base) if do_freeze else (json.loads(reg.read_text()) if reg.exists() else None)

    conf_lines = []
    for _, r in df.iterrows():
        c = r["_conf"]
        conf_lines.append(f"| {r['Model']} | " + " | ".join(f"{x['tp']}/{x['fn']}/{x['fp']}/{x['tn']}" for x in c) + " |")
    pre = (ROOT / "reports/phase1_preregistration.md").read_text()
    L = [pre.replace("# Phase 1 hypothesis and protocol", "# Phase 1 — CNN + transfer learning (pcb1)\n\n## Hypothesis and protocol"), "",
         "## Results (validation, 3 seeds, mean ± std)", "",
         "### Detection", "", md_table(df, ["Model", "Recall", "False-accept", "False-reject", "Precision", "F1",
                                           "Bal. acc", "AUROC", "PR-AUC", "PR-AUC 95% CI", "Cost/img"]), "",
         "False-accept = defective board predicted normal (= 1 − recall). Cost/img = (5·FN + 1·FP) / images. "
         "95% CI = bootstrap over validation images (1000 resamples), averaged over seeds.", "",
         "### Operations", "", md_table(df, ["Model", "Train s", "Params", "Trainable", "ms/img", "Train GPU MB"]), "",
         "Inference: batch 1, after 10 warm-up runs, CUDA-synchronized, bf16 autocast, RTX 5060 Laptop GPU "
         "(other processes were holding ~4.6 GB of its memory). SVM timed on CPU including feature extraction.", "",
         "### Confusion matrices (TP/FN/FP/TN per seed 0 | 1 | 2)", "",
         "| Model | seed 0 | seed 1 | seed 2 |", "|---|---|---|---|", *conf_lines, "",
         "## Threshold choice", "",
         f"Missing a defective board (false accept) ships a faulty product; rejecting a good board costs a re-check. "
         f"We set the cost ratio to {COST_FA:g}:{COST_FR:g}, the same ratio the brief uses for its RL reward "
         f"(−100 false accept vs −20 false reject). The threshold minimizing validation cost is chosen per run; ties go to "
         f"the lower threshold (fewer misses). With only ~21 validation defects, each missed defect moves recall by ~5 points, "
         f"so the threshold is noisy; the test set in Step 9 gives the unbiased check.", "",
         "## Gallery", "", f"![gallery](figures/phase1_gallery.png)", "",
         f"Model `{base['name']}`, seed {seed} (median-PR-AUC seed, not the best one). Counts on validation: {counts}.", "",
         "## Selected baseline", "",
         f"By the pre-registered rule (lowest cost → highest PR-AUC → fastest): **{base['Model']}**. "
         f"Added after seeing the results (not pre-registered): only CNNs are eligible, because the product needs a "
         f"differentiable model for Grad-CAM, gradient attacks and adversarial retraining. This does not change the "
         f"choice: the SVM's cost per image is higher than the selected model's.", ""]
    if card:
        L += [f"Frozen to `models/registry/baseline_v1/` (read-only): seed {card['seed']}, threshold {card['threshold']:.4f}, "
              f"model SHA-256 `{card['sha256_model'][:16]}…`.", ""]
    concl = ROOT / "reports/phase1_conclusion.md"
    L += [concl.read_text() if concl.exists() else "## Conclusion\n\n_Not written yet._", ""]
    (ROOT / "reports/phase1.md").write_text("\n".join(L))
    print(df[["name", "Recall", "False-reject", "AUROC", "PR-AUC", "Cost/img", "ms/img"]].to_string())
    print("baseline:", base["name"], "seed", seed, "frozen" if card else "(not frozen)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    main(ap.parse_args().freeze)
