"""Phase 3: FGSM / PGD (white-box) and transfer attacks on the full pipeline.

python -m src.attacks.run
-> results/phase3/scores.csv  (one row per target x attack x eps x image: score on the REAL service path)
   results/phase3/config.yaml

Attacks are crafted on full-resolution [0,1] images through Pipeline (exact differentiable INTER_AREA),
then the adversarial image is rounded to uint8 and scored through the real service preprocessing
(cv2.INTER_AREA -> model -> threshold). See reports/threat_model.md.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from src.attacks.pipeline import Pipeline
from src.data.cache import VISA, preprocess, read_rgb
from src.models.nets import Net
from src.utils import ROOT, save_run, set_seed

DEV = "cuda"
EPS = [1, 2, 4, 8]                      # in /255
PGD_STEPS, PGD50_EPS = 10, 4
BS = 8
TARGETS = {**{f"P1_s{s}": f"results/phase1/r18_full/seed{s}" for s in range(3)},
           **{f"P2_s{s}": f"results/phase2/G2_L100/seed{s}" for s in range(3)}}
SURROGATES = {"same_arch": "results/phase1/r18_full/seed0", "diff_arch": "results/phase1/scratch/seed0"}
TARGETS_P4 = {**{f"P4_s{s}": f"results/phase4/P4/seed{s}" for s in range(3)},
              **{f"P4G_s{s}": f"results/phase4/P4_GAN/seed{s}" for s in range(3)},
              **{f"Caug_s{s}": f"results/phase4/Caug/seed{s}" for s in range(3)},
              **{f"P4aug_s{s}": f"results/phase4/P4_aug/seed{s}" for s in range(3)},
              **{f"P4WG_s{s}": f"results/phase4/P4W_GAN/seed{s}" for s in range(3)}}
# GAN sensitivity analysis (strict synthetic set): validation only, clean + PGD-10 (test was used once in Step 9)
TARGETS_SENS = {f"P4Gs_s{s}": f"results/sens_gan/P4_GANs/seed{s}" for s in range(3)}


def family(target_name):
    return target_name.rsplit("_s", 1)[0]


def load_model(run_dir):
    run_dir = ROOT / run_dir
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    net = Net(cfg["arch"], pretrained=False).to(DEV).eval()
    net.load_state_dict(torch.load(run_dir / "model.pt", map_location=DEV))
    for p in net.parameters():
        p.requires_grad_(False)
    thr = json.loads((run_dir / "metrics.json").read_text())["threshold"]
    return net, thr


def fgsm(model, x, y, eps):
    x = x.clone().requires_grad_(True)
    F.binary_cross_entropy_with_logits(model(x), y).backward()
    return (x + eps * x.grad.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps, steps, gen):
    """L-inf PGD, step eps/4, uniform random start, maximises BCE w.r.t. the true label."""
    alpha = eps / 4
    noise = (torch.rand(x.shape, generator=gen, device="cpu") * 2 - 1).to(x.device) * eps
    adv = (x + noise).clamp(0, 1)
    for _ in range(steps):
        adv.requires_grad_(True)
        g, = torch.autograd.grad(F.binary_cross_entropy_with_logits(model(adv), y), adv)
        adv = adv.detach() + alpha * g.sign()
        adv = torch.min(torch.max(adv, x - eps), x + eps).clamp(0, 1)
    return adv.detach()


def to_uint8(x):
    """(N,3,H,W) [0,1] -> list of HxWx3 uint8 — what an attacker actually uploads."""
    return [np.round(a.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for a in x]


@torch.no_grad()
def service_scores(net, imgs_u8):
    """Real service path: uint8 full-res -> cv2 INTER_AREA -> [0,1] -> model -> probability."""
    out = []
    for i in range(0, len(imgs_u8), 16):  # chunked: a 217-image batch OOMs once PGD has fragmented the 8 GB GPU
        x = torch.from_numpy(np.stack([preprocess(im) for im in imgs_u8[i:i + 16]])).permute(0, 3, 1, 2).float().div(255).to(DEV)
        out.append(torch.sigmoid(net(x)).cpu().numpy())
    return np.concatenate(out)


def main(TARGETS=TARGETS, out_dir="results/phase3", subset="pcb1", quick=False, split="val"):
    """quick=True: clean + PGD-10 only (used for the extra subsets in Step 8)."""
    set_seed(0)
    idx = pd.read_csv(ROOT / f"data/index_{subset}.csv")
    val = set((ROOT / f"splits/{subset}_{split}.txt").read_text().split())
    rows = idx[idx.image.isin(val)].reset_index(drop=True)
    print("loading", len(rows), "full-resolution validation images")
    imgs = [read_rgb(VISA / p) for p in rows.image]
    hw = imgs[0].shape[:2]
    assert all(im.shape[:2] == hw for im in imgs)
    y_all = torch.tensor(rows.defect.values, dtype=torch.float32)

    targets = {k: load_model(v) for k, v in TARGETS.items()}
    pipes = {k: Pipeline(n, hw).to(DEV) for k, (n, _) in targets.items()}
    out, t0 = [], time.perf_counter()

    def record(tname, attack, eps, scores):
        thr = targets[tname][1]
        for img, y, s in zip(rows.image, rows.defect, scores):
            out.append((tname, family(tname), attack, eps, img, int(y), float(s), thr))

    def batches():
        for i in range(0, len(imgs), BS):
            xb = torch.from_numpy(np.stack(imgs[i:i + BS])).permute(0, 3, 1, 2).float().div(255).to(DEV)
            yield i, xb, y_all[i:i + BS].to(DEV)

    # clean + white-box
    for tname, (net, _) in targets.items():
        pipe = pipes[tname]
        record(tname, "clean", 0, service_scores(net, imgs))
        for e in EPS:
            plan = (("pgd10", PGD_STEPS),) if quick else (("fgsm", None), ("pgd10", PGD_STEPS)) + ((("pgd50", 50),) if e == PGD50_EPS else ())
            for attack, steps in plan:
                gen = torch.Generator().manual_seed(0)
                sc = []
                for i, xb, yb in batches():
                    adv = fgsm(pipe, xb, yb, e / 255) if attack == "fgsm" else pgd(pipe, xb, yb, e / 255, steps, gen)
                    assert (adv - xb).abs().max() <= e / 255 + 1e-6
                    sc.append(service_scores(net, to_uint8(adv)))
                record(tname, attack, e, np.concatenate(sc))
        print(f"{tname} white-box done, {time.perf_counter() - t0:.0f}s", flush=True)

    # transfer: craft on surrogate, send unchanged to every target (except the surrogate itself)
    for sname, sdir in ({} if quick else SURROGATES).items():
        snet, _ = load_model(sdir)
        spipe = Pipeline(snet, hw).to(DEV)
        for e in EPS:
            gen = torch.Generator().manual_seed(0)
            sc = {t: [] for t in targets if TARGETS[t] != sdir}
            for i, xb, yb in batches():
                adv_u8 = to_uint8(pgd(spipe, xb, yb, e / 255, PGD_STEPS, gen))
                for t in sc:
                    sc[t].append(service_scores(targets[t][0], adv_u8))
            for t, v in sc.items():
                record(t, f"transfer_{sname}", e, np.concatenate(v))
        print(f"transfer from {sname} done, {time.perf_counter() - t0:.0f}s", flush=True)

    df = pd.DataFrame(out, columns=["target", "family", "attack", "eps255", "image", "y", "score", "threshold"])
    save_run(ROOT / out_dir, {"targets": TARGETS, "surrogates": SURROGATES, "eps255": EPS,
                                       "pgd_steps": PGD_STEPS, "pgd_step_size": "eps/4", "pgd_random_start": True,
                                       "pgd50_eps255": PGD50_EPS, "norm": "Linf, full-resolution [0,1], rounded to uint8",
                                       "eval_path": "uint8 -> cv2.INTER_AREA 384 -> model -> frozen val threshold",
                                       "split": f"{subset} {split}", "quick": quick}, {"runtime_s": time.perf_counter() - t0, "n_rows": len(df)})
    df.to_csv(ROOT / out_dir / "scores.csv", index=False)
    print("saved", len(df), "rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase4", action="store_true", help="attack the Phase 4 models (P4, P4+GAN, C-aug)")
    ap.add_argument("--sens", action="store_true", help="GAN sensitivity analysis: strict P4+GAN, validation, PGD-10")
    a = ap.parse_args()
    if a.sens:
        main(TARGETS_SENS, "results/sens_gan/attacks", quick=True)
    else:
        main(TARGETS_P4, "results/phase4/attacks") if a.phase4 else main()
