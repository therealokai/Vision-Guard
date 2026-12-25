"""Train one CNN config with one seed (reused by Phase 1, 2 and 4).

python -m src.train configs/phase1/r18_partial.yaml --seed 0
-> results/<cfg.experiment>/<cfg.name>/seed<k>/{config.yaml, metrics.json, model.pt, val_scores.csv}
Model selection: epoch with best VALIDATION PR-AUC. Threshold: cost rule on VALIDATION (src/metrics.py).
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data.cache import load
from src.metrics import choose_threshold, full_report, ranking
from src.models.nets import Net
from src.utils import ROOT, load_config, save_run, set_seed

DEV = "cuda"


def corrupt_batch(xb_uint8: torch.Tensor, rng) -> torch.Tensor:
    """Phase 4 C-aug: with p=0.5 apply one random realistic corruption per image (CPU, uint8)."""
    from src.defense.corruptions import random_train_corruption
    out = xb_uint8.clone()
    for i in range(len(out)):
        if rng.random() < 0.5:
            im = out[i].permute(1, 2, 0).numpy()
            out[i] = torch.from_numpy(random_train_corruption(np.ascontiguousarray(im), rng)).permute(2, 0, 1)
    return out


def pgd384(model, x, y, eps, steps, alpha, pos_weight=None):
    """L-inf PGD at the 384x384 model input (used for adversarial TRAINING and epoch selection).
    Model in eval mode while attacking so BatchNorm running statistics are not updated by attack passes."""
    was_training = model.training
    model.eval()
    adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        adv.requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.binary_cross_entropy_with_logits(model(adv).float(), y, pos_weight=pos_weight)
        g, = torch.autograd.grad(loss, adv)
        adv = torch.min(torch.max(adv.detach() + alpha * g.sign(), x - eps), x + eps).clamp(0, 1)
    model.train(was_training)
    return adv.detach()


def robust_scores(model, X, y, eps, steps=10, bs=32) -> np.ndarray:
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(DEV).float() / 255
        adv = pgd384(model, xb, y[i:i + bs].to(DEV), eps, steps, eps / 4)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(adv).float()).cpu())
    return torch.cat(out).numpy()


def augment(x: torch.Tensor, aug: str) -> torch.Tensor:
    """x float [0,1] (N,3,H,W) on GPU. 'base' = random h/v flips (valid: boards appear in both
    orientations). 'standard' (Phase 2 arm G1) adds brightness/contrast jitter and small shifts."""
    if aug == "none":
        return x
    n = x.shape[0]
    flip_h = torch.rand(n, device=x.device) < 0.5
    flip_v = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip_h.view(-1, 1, 1, 1), x.flip(3), x)
    x = torch.where(flip_v.view(-1, 1, 1, 1), x.flip(2), x)
    if aug == "standard":
        b = (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.2          # brightness +-0.1
        c = 1 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.3      # contrast 0.85-1.15
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - m) * c + m + b).clamp(0, 1)
        dx, dy = np.random.randint(-16, 17, 2)                               # shift <= 16 px (~4%)
        x = torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))
    return x


@torch.no_grad()
def predict_scores(model, X, bs=32) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(DEV, non_blocking=True).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(xb).float()).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def time_inference(model, X, n=50) -> float:
    """ms per image, batch size 1, GPU, after 10 warm-up runs, synchronized (protocol in README)."""
    model.eval()
    xs = [X[i:i + 1].to(DEV).float() / 255 for i in range(min(n + 10, len(X)))]
    for x in xs[:10]:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for x in xs[10:]:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1000 / len(xs[10:])


def run(cfg: dict, seed: int) -> dict:
    set_seed(seed)
    Xtr, ytr, _, _ = load(cfg["subset"], "train", cfg.get("train_defect_ids"))
    n_real = len(Xtr)
    if cfg.get("synthetic"):  # Phase 2 arm G2: audited GAN composites (training assets only, label = defect)
        syn = np.load(ROOT / cfg["synthetic"])["X"]
        Xtr = torch.cat([Xtr, torch.from_numpy(syn).permute(0, 3, 1, 2).contiguous()])
        ytr = torch.cat([ytr, torch.ones(len(syn))])
    Xva, yva, ids_va, _ = load(cfg["subset"], "val")
    model = Net(cfg["arch"]).to(DEV)
    if cfg.get("init_from"):  # warm start (Phase 4 amendment), e.g. results/phase1/r18_full/seed{seed}/model.pt
        model.load_state_dict(torch.load(ROOT / cfg["init_from"].format(seed=seed), map_location=DEV))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-4))
    # matched compute: steps per epoch depend on the REAL training set size only, so extra synthetic
    # images change what is seen, not how many optimizer steps are taken
    steps_per_epoch = int(np.ceil(n_real / cfg["batch_size"]))
    steps = cfg["epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.1)
    pos_weight = ((ytr == 0).sum() / (ytr == 1).sum()).to(DEV)  # class balance, same rule for all
    g = torch.Generator().manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    adv = cfg.get("adv")  # Phase 4: {eps255, steps, step255, mix, ramp_epochs}

    torch.cuda.reset_peak_memory_stats()
    t0, best, history = time.perf_counter(), (-1.0, None, -1), []
    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)[: steps_per_epoch * cfg["batch_size"]]
        tot, seen = 0.0, 0
        for i in range(0, len(perm), cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            xu = corrupt_batch(Xtr[b], np_rng) if cfg.get("corrupt") else Xtr[b]
            xb = augment(xu.to(DEV, non_blocking=True).float() / 255, cfg["aug"])
            yb = ytr[b].to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(model(xb).float(), yb, pos_weight=pos_weight)
            if adv:
                eps = adv["eps255"] / 255 * min(1.0, (ep + 1) / adv["ramp_epochs"])
                xa = pgd384(model, xb, yb, eps, adv["steps"], adv["step255"] / 255, pos_weight)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    la = F.binary_cross_entropy_with_logits(model(xa).float(), yb, pos_weight=pos_weight)
                loss = (1 - adv["mix"]) * loss + adv["mix"] * la
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b); seen += len(b)
        s = predict_scores(model, Xva)
        r = ranking(yva.numpy(), s)
        if adv:  # select on robust validation PR-AUC (PGD-10 at the trained eps, 384x384)
            rr = ranking(yva.numpy(), robust_scores(model, Xva, yva, adv["eps255"] / 255))
            r.update({"robust_auroc": rr["auroc"], "robust_pr_auc": rr["pr_auc"]})
        history.append({"epoch": ep, "train_loss": tot / seen, **r})
        sel = r["robust_pr_auc"] + 1e-6 * r["pr_auc"] if adv else r["pr_auc"]
        if sel > best[0]:
            best = (sel, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
    train_time = time.perf_counter() - t0
    train_mem = torch.cuda.max_memory_allocated() / 2**20

    model.load_state_dict(best[1])
    s = predict_scores(model, Xva)
    t = choose_threshold(yva.numpy(), s)
    torch.cuda.reset_peak_memory_stats()
    ms = time_inference(model, Xva)
    metrics = {
        "split": "val", "best_epoch": best[2], **full_report(yva.numpy(), s, t),
        "ops": {"train_time_s": train_time, "params_total": sum(p.numel() for p in model.parameters()),
                "params_trainable": sum(p.numel() for p in params), "infer_ms_per_image": ms,
                "train_peak_gpu_mb": train_mem, "infer_peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20,
                "n_train": len(Xtr), "n_train_defect": int(ytr.sum()), "n_synthetic": len(Xtr) - n_real,
                "optimizer_steps": steps},
        "history": history,
    }
    out = save_run(ROOT / "results" / cfg["experiment"] / cfg["name"] / f"seed{seed}", {**cfg, "seed": seed}, metrics)
    torch.save(model.state_dict(), out / "model.pt")
    pd.DataFrame({"image": ids_va, "y": yva.numpy().astype(int), "score": s}).to_csv(out / "val_scores.csv", index=False)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    m = run(load_config(a.config), a.seed)
    print(f"{a.config} seed{a.seed}: recall {m['recall']:.3f} FAR {m['false_accept_rate']:.3f} "
          f"FRR {m['false_reject_rate']:.3f} AUROC {m['auroc']:.3f} PR-AUC {m['pr_auc']:.3f} "
          f"best_ep {m['best_epoch']} {m['ops']['train_time_s']:.0f}s")
