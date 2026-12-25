"""Step 9: ONE run of every final model on the untouched TEST split, + shift audit.

python -m src.step9 run      -> results/test/*.json|csv   (refuses to run twice: results/test/RUN_ONCE.lock)
python -m src.step9 report   -> reports/final_test.md
Thresholds, temperatures, REFER bands and checkpoints are the ones frozen on VALIDATION; nothing is tuned here.
"""
import argparse
import datetime as dt
import json
import pickle

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.cache import VISA, load, read_rgb
from src.metrics import full_report, ranking
from src.phase1_report import md_table
from src.utils import ROOT

OUT = ROOT / "results/test"
P1_NAMES = ["svm", "scratch", "r18_frozen", "r50_frozen", "r18_partial", "r18_full"]


def cnn_scores(run_dir, X):
    from src.train import predict_scores
    from src.models.nets import Net
    cfg = yaml.safe_load((ROOT / run_dir / "config.yaml").read_text())
    net = Net(cfg["arch"], pretrained=False).cuda()
    net.load_state_dict(torch.load(ROOT / run_dir / "model.pt", map_location="cuda"))
    return predict_scores(net, X)


def evaluate_runs(X, y, runs):
    out = {}
    for rd in runs:
        thr = json.loads((ROOT / rd / "metrics.json").read_text())["threshold"]
        if rd.startswith("results/phase1/svm"):
            from src.models.classical import features, to_hwc
            pipe = pickle.loads((ROOT / rd / "model.pkl").read_bytes())
            s = 1 / (1 + np.exp(-pipe.decision_function(features(to_hwc(X)))))
        else:
            s = cnn_scores(rd, X)
        out[rd] = {**full_report(y, s, thr), "scores": s.tolist()}
        print("test:", rd, f"recall {out[rd]['recall']:.3f} PR-AUC {out[rd]['pr_auc']:.3f}", flush=True)
    return out


def robust_decisions(subset="pcb1", split="test"):
    """robust_v1 full decision layer (calibrated + REFER band) on the service path."""
    from src.service.registry import load as load_reg
    m = load_reg("robust_v1")
    ids = (ROOT / f"splits/{subset}_{split}.txt").read_text().split()
    idx = pd.read_csv(ROOT / f"data/index_{subset}.csv").set_index("image")
    recs = []
    for i in ids:
        r = m.infer(read_rgb(VISA / i))
        recs.append({"image": i, "y": int(idx.loc[i, "defect"]), "label": idx.loc[i, "label"], "p": r["score"], "verdict": r["verdict"]})
    return pd.DataFrame(recs)


P4_FAMS = {"P4": "P4", "P4G": "P4_GAN", "P4aug": "P4_aug", "P4WG": "P4W_GAN"}  # attack key -> results/phase4 dir


def run(resume=False):
    """Runs once. --resume only continues a crashed run (lock without 'finished'): same frozen models, missing outputs only."""
    lock = OUT / "RUN_ONCE.lock"
    if lock.exists():
        txt = lock.read_text()
        if not resume or "finished" in txt:
            raise SystemExit(f"Test set already used ({txt.strip()}). Step 9 runs once by design.")
        lock.write_text(txt + f"\nresumed after crash {dt.datetime.now().isoformat()} (missing outputs only)")
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        lock.write_text(f"test evaluation started {dt.datetime.now().isoformat()}")
    X, y, ids, M = load("pcb1", "test")
    y = y.numpy()
    if not (OUT / "classifiers.json").exists():
        runs = [f"results/phase1/{n}/seed{s}" for n in P1_NAMES for s in range(3)]
        runs += [f"results/phase2/{a}_L{L}/seed{s}" for L in (25, 50, 100) for a in ("G0", "G1", "G2") for s in range(3)]
        runs += [f"results/phase4/{n}/seed{s}" for n in (*P4_FAMS.values(), "Caug") for s in range(3)]
        res = evaluate_runs(X, y, runs)
        (OUT / "classifiers.json").write_text(json.dumps({"ids": ids, "y": y.tolist(), "runs": res}))
    # robust_v1 decision layer + calibration on test
    if not (OUT / "robust_v1_decisions.csv").exists():
        robust_decisions().to_csv(OUT / "robust_v1_decisions.csv", index=False)
    # attacks on test (PGD-10, quick protocol)
    from src.attacks.run import main as attack
    targets = {**{f"P1_s{s}": f"results/phase1/r18_full/seed{s}" for s in range(3)},
               **{f"P2_s{s}": f"results/phase2/G2_L100/seed{s}" for s in range(3)},
               **{f"{k}_s{s}": f"results/phase4/{v}/seed{s}" for k, v in P4_FAMS.items() for s in range(3)}}
    if not (OUT / "attacks/scores.csv").exists():
        attack(targets, "results/test/attacks", subset="pcb1", quick=True, split="test")
    # corruptions on test (shift: illumination / blur / compression / sensor noise)
    from src.attacks.run import load_model, service_scores
    from src.defense.corruptions import EVAL
    rng = np.random.default_rng(0)
    imgs = [read_rgb(VISA / i) for i in ids]
    cor = []
    for fam, rd in (("P1", "results/phase1/r18_full/seed2"), ("robust_v1", json.loads((ROOT / "models/registry/robust_v1/model.json").read_text())["source_run"])):
        net, thr = load_model(rd)
        for cname, f in {"clean": lambda im, r: im, **EVAL}.items():
            ims = [f(im, rng) for im in imgs]
            s = np.concatenate([service_scores(net, ims[i:i + 16]) for i in range(0, len(ims), 16)])
            cor.append({"model": fam, "corruption": cname, "recall": float((s[y == 1] >= thr).mean()), "frr": float((s[y == 0] >= thr).mean())})
    pd.DataFrame(cor).to_csv(OUT / "corruptions.csv", index=False)
    # product shift: pcb1 models on other boards' test images
    shift = []
    for sub in ("pcb2", "pcb3", "pcb4"):
        sids = (ROOT / f"splits/{sub}_test.txt").read_text().split()
        sidx = pd.read_csv(ROOT / f"data/index_{sub}.csv").set_index("image")
        sy = sidx.loc[sids, "defect"].values
        simgs = [read_rgb(VISA / i) for i in sids]
        for fam, rd in (("baseline_v1", "results/phase1/r18_full/seed2"), ("robust_v1", json.loads((ROOT / "models/registry/robust_v1/model.json").read_text())["source_run"])):
            net, thr = load_model(rd)
            s = np.concatenate([service_scores(net, simgs[i:i + 16]) for i in range(0, len(simgs), 16)])
            shift.append({"model (trained on pcb1)": fam, "test board": sub, **{k: v for k, v in full_report(sy, s, thr).items() if k in
                          ("recall", "false_reject_rate", "auroc", "pr_auc")}})
        # and that subset's own baseline (Step 8), once
        own = f"results/extra/{sub}/phase1/r18_full"
        if (ROOT / own).exists():
            Xs, ys, _, _ = load(sub, "test")
            for k in range(3):
                r = evaluate_runs(Xs, ys.numpy(), [f"{own}/seed{k}"])[f"{own}/seed{k}"]
                shift.append({"model (trained on pcb1)": f"own {sub} baseline seed{k}", "test board": sub,
                              **{kk: r[kk] for kk in ("recall", "false_reject_rate", "auroc", "pr_auc")}})
    pd.DataFrame(shift).to_csv(OUT / "shift.csv", index=False)
    # U-Net (bonus) on test with the validation pixel threshold
    if (ROOT / "results/unet/seed0/model.pt").exists():
        from src.train_unet import UNet, pixel_metrics, predict
        un = []
        for s in range(3):
            net = UNet(pretrained=False).cuda(); net.load_state_dict(torch.load(ROOT / f"results/unet/seed{s}/model.pt"))
            thr = json.loads((ROOT / f"results/unet/seed{s}/metrics.json").read_text())["pixel_threshold"]
            un.append(pixel_metrics(predict(net, X), M, torch.tensor(y), thr))
        (OUT / "unet.json").write_text(json.dumps(un, indent=2))
    # RL (bonus) on test
    if (ROOT / "results/phase5/dqn_main_s0/q.pt").exists():
        from src.rl.dqn import evaluate
        _, rows, main, sens, base, fv, full = evaluate("test")
        (OUT / "rl.json").write_text(json.dumps({"dqn": main, "full_image": {"version": fv, **full},
                                                 "baselines": base.to_dict(orient="records")}, indent=2))
    lock.write_text(lock.read_text() + f"\nfinished {dt.datetime.now().isoformat()}")
    print("Step 9 done")


def ms(v):
    v = np.asarray(v, float); return f"{v.mean():.3f} ± {v.std():.3f}"


def report():
    c = json.loads((OUT / "classifiers.json").read_text())
    runs = c["runs"]
    def fam(prefix):
        R = [runs[f"{prefix}/seed{s}"] for s in range(3)]
        val = [json.loads((ROOT / f"{prefix}/seed{s}/metrics.json").read_text()) for s in range(3)]
        return {"Recall": ms([r["recall"] for r in R]), "False-reject": ms([r["false_reject_rate"] for r in R]),
                "PR-AUC": ms([r["pr_auc"] for r in R]), "AUROC": ms([r["auroc"] for r in R]),
                "Val PR-AUC (for comparison)": ms([v["pr_auc"] for v in val])}
    names = {"results/phase1/svm": "HOG + SVM", "results/phase1/scratch": "A scratch CNN", "results/phase1/r18_frozen": "B ResNet-18 frozen",
             "results/phase1/r50_frozen": "B ResNet-50 frozen", "results/phase1/r18_partial": "C ResNet-18 partial FT",
             "results/phase1/r18_full": "ResNet-18 full FT (P1, baseline family)", "results/phase2/G2_L100": "P2 GAN-augmented (100%)",
             "results/phase4/P4": "P4 PGD-AT", "results/phase4/P4_GAN": "P4+GAN", "results/phase4/P4_aug": "P4_aug (amendment 2)",
             "results/phase4/P4W_GAN": "P4W_GAN (amendment 2)", "results/phase4/Caug": "C-aug"}
    t1 = pd.DataFrame([{"Model": n, **fam(p)} for p, n in names.items()])
    t2 = pd.DataFrame([{"Level": f"{L}%", **{a: ms([runs[f"results/phase2/{a}_L{L}/seed{s}"]["pr_auc"] for s in range(3)]) for a in ("G0", "G1", "G2")}}
                       for L in (25, 50, 100)])
    d = pd.read_csv(OUT / "robust_v1_decisions.csv")
    dec = pd.crosstab(d.y.map({0: "good board", 1: "defective board"}), d.verdict).reset_index().rename(columns={"y": "Truth"})
    from src.defense.evaluate import ece
    pertype = d[d.y == 1].assign(t=lambda x: [l if "," not in l else "multi" for l in x.label]).groupby("t").verdict.value_counts().unstack(fill_value=0).reset_index()
    a = pd.read_csv(OUT / "attacks/scores.csv")
    att = []
    for f in ("P1", "P2", *P4_FAMS):
        r = {"Family": f}
        for e in (0, 1, 2, 4, 8):
            q = a[(a.family == f) & (a.y == 1) & ((a.attack == "clean") if e == 0 else ((a.attack == "pgd10") & (a.eps255 == e)))]
            r["clean" if e == 0 else f"PGD ε={e}/255"] = ms(q.groupby("target").apply(lambda x: (x.score >= x.threshold).mean(), include_groups=False).values)
        att.append(r)
    att = pd.DataFrame(att)
    cor = pd.read_csv(OUT / "corruptions.csv").round(3)
    sh = pd.read_csv(OUT / "shift.csv").round(3)
    L = ["# Step 9 — Final evaluation on the untouched test set (run once)", "",
         f"Lock file: `results/test/RUN_ONCE.lock` — {(OUT / 'RUN_ONCE.lock').read_text().strip()}. All thresholds, temperatures, "
         "REFER bands and checkpoints were frozen on validation before this run. pcb1 test: "
         f"{len(c['y'])} images, {int(sum(c['y']))} defective.", "",
         "## Image-level detection (pcb1 test, 3 seeds, validation-chosen thresholds)", "", md_table(t1, list(t1.columns)), "",
         "## Phase 2 arms on test (PR-AUC)", "", md_table(t2, list(t2.columns)), "",
         "## robust_v1 decision layer (PASS / REFER / FAIL) on test", "", md_table(dec, list(dec.columns)), "",
         f"Calibration on test: ECE = {ece(d.p.values, d.y.values):.4f} (calibrated probabilities).", "",
         "### By defect type (robust_v1, defective test boards)", "", md_table(pertype, list(pertype.columns)), "",
         "## Attacks on test (recall on defective boards, PGD-10, full resolution, uint8)", "", md_table(att, list(att.columns)), "",
         "## Shift audit", "", "### Image corruptions on test (recall / false-reject)", "", md_table(cor, list(cor.columns)), "",
         "### Product shift: pcb1 models on other boards (and each board's own baseline)", "", md_table(sh, list(sh.columns)), ""]
    if (OUT / "unet.json").exists():
        u = json.loads((OUT / "unet.json").read_text())
        L += ["## U-Net (bonus) on test", "", md_table(pd.DataFrame([{"Metric": k, "Mean ± std": ms([x[k] for x in u])} for k in
                                                                   ("dice_mean_defective", "iou_mean_defective", "pixel_auroc", "pixel_precision", "pixel_recall")]),
                                                     ["Metric", "Mean ± std"]), ""]
    if (OUT / "rl.json").exists():
        r = json.loads((OUT / "rl.json").read_text())
        m = pd.DataFrame(r["dqn"])
        b = pd.DataFrame(r["baselines"])
        rows = [{"Policy": "DQN (3 seeds)", **{k: f"{m[k].mean():.2f}" for k in m.columns}},
                {"Policy": f"full-image {r['full_image']['version']}", **{k: ("-" if v is None or isinstance(v, str) else f"{v:.2f}") for k, v in r["full_image"].items() if k != "version"}}]
        for pol, g in b.groupby("policy"):
            for k in (4, 8, 16):
                rr = g[g.k == k].iloc[0]; rows.append({"Policy": f"{pol} k={k}", **{c_: f"{rr[c_]:.2f}" for c_ in m.columns}})
        tt = pd.DataFrame(rows)
        L += ["## RL inspection policy (bonus) on test", "", md_table(tt, list(tt.columns)), ""]
    cc = ROOT / "reports/final_test_conclusion.md"
    L += [cc.read_text() if cc.exists() else "## Conclusion\n\n_Not written yet._", ""]
    (ROOT / "reports/final_test.md").write_text("\n".join(L))
    print("\n".join(L)[:6000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "report"])
    ap.add_argument("--resume", action="store_true", help="continue a crashed run (never a finished one)")
    a = ap.parse_args()
    run(a.resume) if a.what == "run" else report()
