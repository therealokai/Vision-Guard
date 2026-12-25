"""Phase 4 evaluation beyond the standard attacks.

python -m src.defense.evaluate corruptions                -> results/phase4/corruptions.csv
python -m src.defense.evaluate calibrate  <run_dir>       -> results/phase4/calibration.json + figure
python -m src.defense.evaluate adaptive   <run_dir>       -> results/phase4/adaptive.json
All on pcb1 validation, full resolution, real service path (uint8 -> cv2 INTER_AREA -> model).
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.attacks.pipeline import Pipeline
from src.attacks.run import load_model, service_scores, to_uint8
from src.data.cache import VISA, preprocess, read_rgb
from src.defense.corruptions import EVAL
from src.utils import ROOT

COST_FA, COST_FR, COST_REFER = 5.0, 1.0, 0.25   # brief's RL costs -100 / -20 / -5, rescaled
MODELS = {"P1": "results/phase1/r18_full", "P2": "results/phase2/G2_L100", "P4": "results/phase4/P4",
          "P4G": "results/phase4/P4_GAN", "Caug": "results/phase4/Caug", "P4aug": "results/phase4/P4_aug",
          "P4WG": "results/phase4/P4W_GAN"}


def val_images():
    idx = pd.read_csv(ROOT / "data/index_pcb1.csv")
    val = set((ROOT / "splits/pcb1_val.txt").read_text().split())
    rows = idx[idx.image.isin(val)].reset_index(drop=True)
    return rows, [read_rgb(VISA / p) for p in rows.image]


# ---------------------------------------------------------------- corruptions
def corruptions():
    rows, imgs = val_images()
    rng = np.random.default_rng(0)
    corrupted = {"clean": imgs, **{k: [f(im, rng) for im in imgs] for k, f in EVAL.items()}}
    out = []
    for fam, base in MODELS.items():
        for s in range(3):
            net, thr = load_model(f"{base}/seed{s}")
            for cname, ims in corrupted.items():
                sc = np.concatenate([service_scores(net, ims[i:i + 16]) for i in range(0, len(ims), 16)])
                for img, y, v in zip(rows.image, rows.defect, sc):
                    out.append((fam, s, cname, img, int(y), float(v), thr))
        print("corruptions done:", fam, flush=True)
    df = pd.DataFrame(out, columns=["family", "seed", "corruption", "image", "y", "score", "threshold"])
    df.to_csv(ROOT / "results/phase4/corruptions.csv", index=False)


# ---------------------------------------------------------------- calibration + REFER band
def ece(p, y, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b) if b < 1 else (p >= a) & (p <= b)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def refer_band(p, y):
    """(t_low, t_high) minimising 5*FN + 1*FP + 0.25*REFER on validation; thresholds at score midpoints."""
    u = np.unique(p)
    c = np.concatenate([[u[0] - 1e-9], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-9]])
    best = None
    for i, lo in enumerate(c):
        for hi in c[i:]:
            fn = ((p < lo) & (y == 1)).sum(); fp = ((p >= hi) & (y == 0)).sum()
            ref = ((p >= lo) & (p < hi)).sum()
            cost = (COST_FA * fn + COST_FR * fp + COST_REFER * ref) / len(y)
            if best is None or cost < best[0] - 1e-12:
                best = (cost, float(lo), float(hi), int(fn), int(fp), int(ref))
    return dict(zip(["cost_per_image", "t_low", "t_high", "fn", "fp", "refer"], best))


def calibrate(run_dir):
    rows, imgs = val_images()
    net, thr = load_model(run_dir)
    p = np.concatenate([service_scores(net, imgs[i:i + 16]) for i in range(0, len(imgs), 16)]).astype(np.float64)
    y = rows.defect.values
    logit = np.log(np.clip(p, 1e-12, 1 - 1e-12) / np.clip(1 - p, 1e-12, 1))
    Ts = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    nll = [float(np.mean(np.logaddexp(0, -logit / T) * y + np.logaddexp(0, logit / T) * (1 - y))) for T in Ts]
    T = float(Ts[int(np.argmin(nll))])
    pc = 1 / (1 + np.exp(-logit / T))
    band = refer_band(pc, y)
    res = {"run_dir": run_dir, "temperature": T, "nll_before": nll[int(np.argmin(np.abs(Ts - 1)))], "nll_after": min(nll),
           "ece_before": ece(p, y), "ece_after": ece(pc, y), "threshold_uncalibrated": thr,
           "threshold_calibrated": float(1 / (1 + np.exp(-np.log(thr / (1 - thr)) / T))), "refer_band": band,
           "note": "fitted on clean pcb1 validation; calibration is not an adversarial defense"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for k, (q, lab) in enumerate(((p, f"before (ECE {res['ece_before']:.3f})"), (pc, f"after T={T:.2f} (ECE {res['ece_after']:.3f})"))):
        edges = np.linspace(0, 1, 11)
        mids, acc, cnt = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (q >= a) & (q <= b if b == 1 else q < b)
            if m.any():
                mids.append(q[m].mean()); acc.append(y[m].mean()); cnt.append(m.sum())
        ax[k].plot([0, 1], [0, 1], "k--", lw=1)
        ax[k].scatter(mids, acc, s=[20 + c for c in cnt], alpha=0.7)
        ax[k].set_title(lab); ax[k].set_xlabel("predicted defect probability"); ax[k].set_ylabel("observed defect rate")
        ax[k].axvspan(band["t_low"], band["t_high"], color="orange", alpha=0.15) if k == 1 else None
    fig.suptitle("Reliability diagram, pcb1 validation (bubble size = images); orange = REFER band")
    fig.tight_layout(); fig.savefig(ROOT / "reports/figures/phase4_calibration.png", dpi=85); plt.close(fig)
    (ROOT / "results/phase4/calibration.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


# ---------------------------------------------------------------- adaptive attacks
def margin_pgd(pipe, x, target_logit, eps, steps, restarts, gen):
    """Adaptive white-box: maximise (target_logit - logit) i.e. push defective boards below the PASS boundary.
    Margin loss (no saturation of BCE), several random restarts, keep the best per image."""
    best = x.clone(); best_val = torch.full((len(x),), -1e9, device=x.device)
    alpha = eps / 8
    for r in range(restarts):
        adv = (x + (torch.rand(x.shape, generator=gen).to(x.device) * 2 - 1) * eps).clamp(0, 1)
        for _ in range(steps):
            adv.requires_grad_(True)
            obj = target_logit - pipe(adv)
            g, = torch.autograd.grad(obj.sum(), adv)
            adv = torch.min(torch.max(adv.detach() + alpha * g.sign(), x - eps), x + eps).clamp(0, 1)
        with torch.no_grad():
            val = target_logit - pipe(adv)
        upd = val > best_val
        best[upd] = adv[upd]; best_val = torch.where(upd, val, best_val)
    return best


@torch.no_grad()
def service_logits(net, imgs_u8):
    """Same real service path as service_scores, but returns logits (probabilities saturate in float32)."""
    x = torch.from_numpy(np.stack([preprocess(im) for im in imgs_u8])).permute(0, 3, 1, 2).float().div(255).cuda()
    return net(x).double().cpu().numpy()


def square_attack(net, imgs_u8, y, eps255, target_prob, n_queries, seed=0, grid=384):
    """Gradient-free L-inf Square Attack (Andriushchenko et al., 2020), simplified for one score.
    Queries ONLY the real service path. Defective boards (y=1): minimise score; good (y=0): maximise.
    The perturbation lives on a grid x grid lattice and is upsampled (nearest) to full resolution: pixel-level
    stripes would be averaged away by the service's area downscale (first version failed for that reason).
    The full-resolution perturbation is still bounded by eps255 (asserted)."""
    import cv2
    rng = np.random.default_rng(seed)
    x = np.stack(imgs_u8).astype(np.int16)
    n, H, W, C = x.shape
    sign = np.where(y == 1, 1.0, -1.0)                                   # objective = sign * logit (minimise)
    target = float(np.log(target_prob / (1 - target_prob)))                 # success boundary as a logit
    delta = rng.choice([-eps255, eps255], size=(n, 1, grid, C)).astype(np.int16) * np.ones((1, grid, 1, 1), np.int16)
    up = lambda d: cv2.resize(d.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int16)
    make = lambda d: np.stack([np.clip(x[i] + up(d[i]), 0, 255) for i in range(n)])
    def f(a):
        return sign * np.concatenate([service_logits(net, list(a[i:i + 16].astype(np.uint8))) for i in range(0, n, 16)])
    loss = f(make(delta))
    for q in range(n_queries):
        p = 0.05 * 0.5 ** sum(q > t for t in (10, 50, 200, 500, 1000, 2000))   # square-size schedule
        s = max(int(round(np.sqrt(p * grid * grid))), 1)
        cand = delta.copy()
        active = [(sign[i] > 0 and loss[i] >= target) or (sign[i] < 0 and -loss[i] < target) for i in range(n)]
        if not any(active):
            break
        for i in np.where(active)[0]:
            r, c = rng.integers(0, grid - s + 1), rng.integers(0, grid - s + 1)
            cand[i, r:r + s, c:c + s] = rng.choice([-eps255, eps255], size=(1, 1, C))
        new = f(make(cand))
        better = (new < loss) & np.array(active)
        delta[better] = cand[better]; loss[better] = new[better]
    assert np.abs(make(delta) - x).max() <= eps255
    return 1 / (1 + np.exp(-sign * loss))                                    # back to probabilities


def adaptive(run_dir):
    rows, imgs = val_images()
    cal = json.loads((ROOT / "results/phase4/calibration.json").read_text())
    assert cal["run_dir"] == run_dir, "calibrate the same model first"
    net, _ = load_model(run_dir)
    T, t_low, t_high = cal["temperature"], cal["refer_band"]["t_low"], cal["refer_band"]["t_high"]
    # decision layer on calibrated probability; PASS needs calibrated p < t_low  <=>  raw logit < T*logit(t_low)
    pass_logit = T * float(np.log(t_low / (1 - t_low)))
    to_raw = lambda pc: 1 / (1 + np.exp(-T * np.log(pc / (1 - pc))))
    def decisions(raw):
        pc = 1 / (1 + np.exp(-np.log(np.clip(raw, 1e-12, 1 - 1e-12) / np.clip(1 - raw, 1e-12, 1)) / T))
        return np.where(pc < t_low, "PASS", np.where(pc >= t_high, "FAIL", "REFER"))
    d_idx = np.where(rows.defect.values == 1)[0]
    dimgs = [imgs[i] for i in d_idx]
    res = {"run_dir": run_dir, "n_defective": len(d_idx), "temperature": T, "t_low": t_low, "t_high": t_high, "attacks": {}}
    clean = decisions(service_scores(net, dimgs))
    res["attacks"]["clean"] = {k: int((clean == k).sum()) for k in ("PASS", "REFER", "FAIL")}
    pipe = Pipeline(net, dimgs[0].shape[:2]).cuda()
    for e in (1, 2, 4, 8):
        gen = torch.Generator().manual_seed(0)
        advs = []
        for i in range(0, len(dimgs), 4):
            xb = torch.from_numpy(np.stack(dimgs[i:i + 4])).permute(0, 3, 1, 2).float().div(255).cuda()
            advs += to_uint8(margin_pgd(pipe, xb, torch.tensor(pass_logit, device="cuda"), e / 255, 100, 5, gen))
        dec = decisions(service_scores(net, advs))
        res["attacks"][f"adaptive_pgd100x5_eps{e}"] = {k: int((dec == k).sum()) for k in ("PASS", "REFER", "FAIL")}
        print(e, res["attacks"][f"adaptive_pgd100x5_eps{e}"], flush=True)
    # gradient-free check for gradient masking, with the UNDEFENDED baseline_v1 as reference (same budget)
    bnet, bthr = load_model("results/phase1/r18_full/seed2")
    for e in (4, 8):
        sc = square_attack(net, dimgs, np.ones(len(dimgs), int), e, to_raw(t_low), 1000)
        dec = decisions(sc)
        res["attacks"][f"square1000_eps{e}"] = {k: int((dec == k).sum()) for k in ("PASS", "REFER", "FAIL")}
        sb = square_attack(bnet, dimgs, np.ones(len(dimgs), int), e, bthr, 1000)
        res["attacks"][f"square1000_eps{e}_reference_undefended_baseline_v1"] = {
            "PASS (missed)": int((sb < bthr).sum()), "FAIL": int((sb >= bthr).sum())}
        print("square", e, res["attacks"][f"square1000_eps{e}"], "| undefended ref:",
              res["attacks"][f"square1000_eps{e}_reference_undefended_baseline_v1"], flush=True)
    (ROOT / "results/phase4/adaptive.json").write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["corruptions", "calibrate", "adaptive"])
    ap.add_argument("run_dir", nargs="?")
    a = ap.parse_args()
    {"corruptions": lambda: corruptions(), "calibrate": lambda: calibrate(a.run_dir), "adaptive": lambda: adaptive(a.run_dir)}[a.what]()
