"""BONUS (Step 2): U-Net segmentation of defects on VisA masks, ResNet-18 encoder.

python -m src.train_unet --seed 0      -> results/unet/seed<k>/{metrics.json, model.pt, config.yaml}
python -m src.train_unet --report      -> reports/unet.md (3 seeds, pixel-level metrics kept separate from image-level)
Train split only; pixel threshold chosen on validation (max pixel F1) — validation metrics at that threshold are
optimistic; pixel AUROC is threshold-free.
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torchvision.models import ResNet18_Weights, resnet18

from src.data.cache import load
from src.models.nets import Normalize
from src.phase1_report import md_table
from src.utils import ROOT, save_run, set_seed

DEV = "cuda"
CFG = {"subset": "pcb1", "epochs": 40, "batch_size": 8, "lr": 3.0e-4, "weight_decay": 1.0e-4, "aug": "h/v flips",
       "loss": "BCE(pos_weight=10) + soft Dice on defective images", "encoder": "resnet18 IMAGENET1K_V1", "input": 384}


class UNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.norm = Normalize()
        self.e0 = nn.Sequential(r.conv1, r.bn1, r.relu)          # 1/2, 64
        self.e1 = nn.Sequential(r.maxpool, r.layer1)             # 1/4, 64
        self.e2, self.e3, self.e4 = r.layer2, r.layer3, r.layer4  # 1/8 128, 1/16 256, 1/32 512

        def up(i, skip, o):
            return nn.ModuleDict({"c": nn.Sequential(nn.Conv2d(i + skip, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                                                     nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1, bias=False),
                                                     nn.BatchNorm2d(o), nn.ReLU(True))})
        self.d3, self.d2, self.d1, self.d0 = up(512, 256, 256), up(256, 128, 128), up(128, 64, 64), up(64, 64, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        x = self.norm(x)
        s0 = self.e0(x); s1 = self.e1(s0); s2 = self.e2(s1); s3 = self.e3(s2); z = self.e4(s3)
        for d, s in ((self.d3, s3), (self.d2, s2), (self.d1, s1), (self.d0, s0)):
            z = d["c"](torch.cat([F.interpolate(z, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        return F.interpolate(self.out(z), scale_factor=2, mode="bilinear", align_corners=False)[:, 0]


@torch.no_grad()
def predict(model, X, bs=16):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(X[i:i + bs].to(DEV).float() / 255).float()).cpu())
    return torch.cat(out)


def pixel_metrics(P, M, y, thr=None):
    """P probs (N,H,W), M masks, y image labels. Dice/IoU per defective image; pixel AUROC on a fixed pixel sample."""
    rng = np.random.default_rng(0)
    p, m = P.numpy().ravel(), M.numpy().ravel().astype(int)
    pos = np.where(m == 1)[0]; neg = rng.choice(np.where(m == 0)[0], size=min(2_000_000, (m == 0).sum()), replace=False)
    sel = np.concatenate([pos, neg])
    auroc = float(roc_auc_score(m[sel], p[sel]))
    if thr is None:  # max pixel F1 over a grid (validation only)
        f1s = []
        for t in np.linspace(0.05, 0.95, 19):
            b = p >= t; tp = (b & (m == 1)).sum(); f1s.append(2 * tp / max(b.sum() + m.sum(), 1))
        thr = float(np.linspace(0.05, 0.95, 19)[int(np.argmax(f1s))])
    b = P >= thr
    dice, iou = [], []
    for i in np.where(y.numpy() == 1)[0]:
        inter = (b[i] & (M[i] == 1)).sum().item(); a, g = b[i].sum().item(), M[i].sum().item()
        dice.append(2 * inter / max(a + g, 1)); iou.append(inter / max(a + g - inter, 1))
    tp = (b & (M == 1)).sum().item()
    return {"pixel_threshold": thr, "pixel_auroc": auroc, "dice_mean_defective": float(np.mean(dice)),
            "iou_mean_defective": float(np.mean(iou)), "pixel_precision": tp / max(b.sum().item(), 1),
            "pixel_recall": tp / max(int(M.sum()), 1),
            "image_auroc_from_max_pixel": float(roc_auc_score(y.numpy(), P.flatten(1).max(1).values.numpy()))}


def run(seed):
    set_seed(seed)
    Xtr, ytr, _, Mtr = load(CFG["subset"], "train")
    Xva, yva, ids, Mva = load(CFG["subset"], "val")
    model = UNet().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    steps = CFG["epochs"] * int(np.ceil(len(Xtr) / CFG["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG["lr"], total_steps=steps, pct_start=0.1)
    g = torch.Generator().manual_seed(seed)
    best, t0 = (-1, None, -1), time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for ep in range(CFG["epochs"]):
        model.train()
        for b in torch.randperm(len(Xtr), generator=g).split(CFG["batch_size"]):
            x = Xtr[b].to(DEV).float() / 255; m = Mtr[b].to(DEV).float(); yb = ytr[b].to(DEV)
            fh = torch.rand(len(b), device=DEV) < 0.5; fv = torch.rand(len(b), device=DEV) < 0.5
            x = torch.where(fh.view(-1, 1, 1, 1), x.flip(3), x); m = torch.where(fh.view(-1, 1, 1), m.flip(2), m)
            x = torch.where(fv.view(-1, 1, 1, 1), x.flip(2), x); m = torch.where(fv.view(-1, 1, 1), m.flip(1), m)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x).float()
            loss = F.binary_cross_entropy_with_logits(lg, m, pos_weight=torch.tensor(10.0, device=DEV))
            if yb.sum() > 0:
                pr = torch.sigmoid(lg[yb == 1]); mm = m[yb == 1]
                loss = loss + (1 - (2 * (pr * mm).sum((1, 2)) + 1) / (pr.sum((1, 2)) + mm.sum((1, 2)) + 1)).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if ep % 5 == 4 or ep == CFG["epochs"] - 1:   # model selection on validation pixel AUROC
            r = pixel_metrics(predict(model, Xva), Mva, yva)
            if r["pixel_auroc"] > best[0]:
                best = (r["pixel_auroc"], {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
    train_time, mem = time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 2**20
    model.load_state_dict(best[1])
    P = predict(model, Xva)
    m = {"split": "val", "best_epoch": best[2], **pixel_metrics(P, Mva, yva),
         "ops": {"train_time_s": train_time, "train_peak_gpu_mb": mem, "params_total": sum(p.numel() for p in model.parameters())}}
    out = save_run(ROOT / f"results/unet/seed{seed}", {**CFG, "seed": seed}, m)
    torch.save(model.state_dict(), out / "model.pt")
    if seed == 0:
        d = np.where(yva.numpy() == 1)[0][:6]
        fig, ax = plt.subplots(3, 6, figsize=(18, 9))
        for c, i in enumerate(d):
            ax[0, c].imshow(Xva[i].permute(1, 2, 0)); ax[1, c].imshow(Mva[i], cmap="gray"); ax[2, c].imshow(P[i], cmap="magma", vmin=0, vmax=1)
            ax[0, c].set_title(ids[i].split("/")[-1], fontsize=8)
            for r_ in range(3):
                ax[r_, c].axis("off")
        ax[0, 0].set_ylabel("image"); fig.suptitle("U-Net seed 0, validation defective boards — rows: image / ground-truth mask / predicted probability")
        fig.tight_layout(); fig.savefig(ROOT / "reports/figures/unet_examples.png", dpi=60); plt.close(fig)
    print(json.dumps({k: v for k, v in m.items() if k != "ops"}))
    return m


def report():
    R = [json.loads((ROOT / f"results/unet/seed{s}/metrics.json").read_text()) for s in range(3)]
    keys = ["dice_mean_defective", "iou_mean_defective", "pixel_auroc", "pixel_precision", "pixel_recall", "image_auroc_from_max_pixel"]
    import pandas as pd
    t = pd.DataFrame([{"Metric": k, "Mean ± std (3 seeds)": f"{np.mean([r[k] for r in R]):.3f} ± {np.std([r[k] for r in R]):.3f}",
                       "Per seed": ", ".join(f"{r[k]:.3f}" for r in R)} for k in keys])
    L = ["# BONUS — U-Net defect segmentation (pcb1)", "",
         "ResNet-18 encoder (ImageNet) + 4-stage skip-connection decoder, 384×384 input, trained on TRAIN masks only "
         "(normal images contribute empty masks), BCE (pos_weight 10) + soft Dice on defective images, 40 epochs, flips. "
         "Checkpoint chosen on validation pixel AUROC; pixel threshold = max pixel-F1 on validation.", "",
         "## Pixel-level metrics (validation, 21 defective / 217 images) — kept separate from image-level metrics", "",
         md_table(t, list(t.columns)), "",
         "Dice / IoU are averaged over defective images at the validation-chosen pixel threshold (optimistic). Pixel "
         "AUROC uses every defect pixel and a fixed random sample of 2 M normal pixels (threshold-free). The last row is an "
         "*image-level* score (max pixel probability), reported only for comparison with Phase 1.", "",
         f"Training time {np.mean([r['ops']['train_time_s'] for r in R]):.0f} s per seed, "
         f"{R[0]['ops']['params_total'] / 1e6:.1f} M parameters.", "", "![examples](figures/unet_examples.png)", ""]
    c = ROOT / "reports/unet_conclusion.md"
    L += [c.read_text() if c.exists() else "## Conclusion\n\n_Not written yet._"]
    (ROOT / "reports/unet.md").write_text("\n".join(L) + "\n")
    print(t.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report() if a.report else run(a.seed)
