"""Phase 5 tile pipeline: tile cache, tile labels, thumbnail saliency, patch detector (2-fold + full), cached scores.

python -m src.rl.tiles cache      # CPU: data/cache/pcb1_tiles192.npy, tile labels, saliency -> results/phase5/tiles_meta.npz
python -m src.rl.tiles train      # GPU: patch detectors fold0, fold1, full -> results/phase5/patch_*/
python -m src.rl.tiles score      # cached patch scores for every image x tile -> results/phase5/patch_scores.npz
"""
import argparse
import json
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data.cache import VISA, cache_paths, read_rgb
from src.metrics import choose_threshold, ranking
from src.models.nets import Net
from src.utils import ROOT, set_seed

G = 4                      # 4x4 tiles
TS = 192                   # tile input size for the patch detector
DEV = "cuda"
META = ROOT / "results/phase5/tiles_meta.npz"
TILES = ROOT / "data/cache/pcb1_tiles192.npy"


def tile_boxes(h, w):
    return [(r * h // G, (r + 1) * h // G, c * w // G, (c + 1) * w // G) for r in range(G) for c in range(G)]


def build_cache():
    idx = pd.read_csv(ROOT / "data/index_pcb1.csv")
    n = len(idx)
    T = np.lib.format.open_memmap(TILES, "w+", np.uint8, (n, G * G, TS, TS, 3))
    M384 = np.load(cache_paths("pcb1")[1], mmap_mode="r")
    labels = np.zeros((n, G * G), np.uint8)
    thumbs = np.zeros((n, 48, 48), np.float32)
    for i, p in enumerate(idx.image):
        img = read_rgb(VISA / p)
        for k, (r0, r1, c0, c1) in enumerate(tile_boxes(*img.shape[:2])):
            T[i, k] = cv2.resize(img[r0:r1, c0:c1], (TS, TS), interpolation=cv2.INTER_AREA)
        for k, (r0, r1, c0, c1) in enumerate(tile_boxes(384, 384)):
            labels[i, k] = int(M384[i, r0:r1, c0:c1].sum() >= 2)
        thumbs[i] = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (48, 48), interpolation=cv2.INTER_AREA) / 255
    T.flush()
    train = set((ROOT / "splits/pcb1_train.txt").read_text().split())
    is_tr_norm = np.array([(p in train) and d == 0 for p, d in zip(idx.image, idx.defect)])
    mean_n = thumbs[is_tr_norm].mean(0)
    # saliency per tile: |thumb - mean normal| averaged per tile, min over 0 / 180 degree orientation
    d0 = np.abs(thumbs - mean_n); d1 = np.abs(thumbs - mean_n[::-1, ::-1])
    use = np.where(d0.mean((1, 2)) <= d1.mean((1, 2)), 0, 1)
    dif = np.where(use[:, None, None] == 0, d0, d1)
    sal = np.stack([dif[:, r * 12:(r + 1) * 12, c * 12:(c + 1) * 12].mean((1, 2)) for r in range(G) for c in range(G)], 1)
    sal = sal / np.percentile(sal, 99)
    META.parent.mkdir(parents=True, exist_ok=True)
    np.savez(META, labels=labels, saliency=sal.astype(np.float32), image=idx.image.values, defect=idx.defect.values)
    print("tiles cached", T.shape, "defect tiles:", int(labels.sum()), "of", labels.size)


def split_ids(name):
    return set((ROOT / f"splits/pcb1_{name}.txt").read_text().split())


def init_weights():
    for v in ("robust_v1", "baseline_v1"):
        d = ROOT / "models/registry" / v
        if (d / "model.pt").exists():
            return v, d / "model.pt"


def train_patch(name, img_rows, seed=0, epochs=8, bs=64, lr=1e-4):
    """Fine-tune ResNet-18 (init = robust CNN weights) on tiles of the given image rows."""
    set_seed(seed)
    meta = np.load(META, allow_pickle=True)
    T = np.load(TILES, mmap_mode="r")
    X = torch.from_numpy(np.ascontiguousarray(T[img_rows].reshape(-1, TS, TS, 3))).permute(0, 3, 1, 2)
    y = torch.from_numpy(meta["labels"][img_rows].reshape(-1).astype(np.float32))
    src, path = init_weights()
    net = Net("r18_full", pretrained=False).to(DEV)
    net.load_state_dict(torch.load(path, map_location=DEV))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    pw = ((y == 0).sum() / (y == 1).sum()).to(DEV)
    g = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    for ep in range(epochs):
        net.train()
        for b in torch.randperm(len(X), generator=g).split(bs):
            xb = X[b].to(DEV).float() / 255
            if torch.rand(1) < 0.5:
                xb = xb.flip(3)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(net(xb).float(), y[b].to(DEV), pos_weight=pw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    out = ROOT / f"results/phase5/patch_{name}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out / "model.pt")
    (out / "info.json").write_text(json.dumps({"init": src, "n_images": len(img_rows), "n_tiles": len(X), "epochs": epochs,
                                               "train_time_s": time.perf_counter() - t0, "seed": seed}))
    return net


@torch.no_grad()
def score_rows(net, rows, bs=128):
    T = np.load(TILES, mmap_mode="r")
    net.eval()
    out = []
    for i in range(0, len(rows), 8):
        x = torch.from_numpy(np.ascontiguousarray(T[rows[i:i + 8]].reshape(-1, TS, TS, 3))).permute(0, 3, 1, 2)
        s = []
        for j in range(0, len(x), bs):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s.append(torch.sigmoid(net(x[j:j + bs].to(DEV).float() / 255).float()).cpu())
        out.append(torch.cat(s).view(-1, G * G))
    return torch.cat(out).numpy()


def train_all():
    meta = np.load(META, allow_pickle=True)
    images = meta["image"]
    tr = np.array([i for i, p in enumerate(images) if p in split_ids("train")])
    rng = np.random.default_rng(0)
    perm = rng.permutation(tr)
    # stratified 2-fold over TRAIN images (defects split evenly)
    d = perm[meta["defect"][perm] == 1]; n = perm[meta["defect"][perm] == 0]
    folds = [np.concatenate([d[0::2], n[0::2]]), np.concatenate([d[1::2], n[1::2]])]
    np.save(ROOT / "results/phase5/folds.npy", np.array(folds, dtype=object), allow_pickle=True)
    for k in (0, 1):
        train_patch(f"fold{k}", np.sort(folds[k]))
        print("patch fold", k, "done", flush=True)
    train_patch("full", np.sort(tr))
    print("patch full done", flush=True)


def score_all():
    meta = np.load(META, allow_pickle=True)
    images = meta["image"]
    folds = np.load(ROOT / "results/phase5/folds.npy", allow_pickle=True)
    S = np.full((len(images), G * G), np.nan, np.float32)
    def load_net(name):
        net = Net("r18_full", pretrained=False).to(DEV)
        net.load_state_dict(torch.load(ROOT / f"results/phase5/patch_{name}/model.pt", map_location=DEV))
        return net
    for k in (0, 1):  # out-of-fold scores for TRAIN images
        rows = np.sort(folds[1 - k]); S[rows] = score_rows(load_net(f"fold{k}"), rows)
    full = load_net("full")
    other = np.array([i for i, p in enumerate(images) if p not in split_ids("train")])
    S[other] = score_rows(full, other)
    assert not np.isnan(S).any()
    # timing: one patch call vs one full-image call (batch 1, GPU, synchronized)
    x = torch.rand(1, 3, TS, TS, device=DEV)
    xf = torch.rand(1, 3, 384, 384, device=DEV)
    def t(f, n=200):
        for _ in range(20):
            f()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(n):
            f()
        torch.cuda.synchronize(); return (time.perf_counter() - t0) * 1000 / n
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ms_patch, ms_full = t(lambda: full(x)), t(lambda: full(xf))
    tr = np.array([p in split_ids("train") for p in images])
    va = np.array([p in split_ids("val") for p in images])
    lab = meta["labels"]
    tile_auc_val = ranking(lab[va].ravel(), S[va].ravel())
    img_tr = S[tr].max(1); tau = choose_threshold(meta["defect"][tr], img_tr)
    np.savez(ROOT / "results/phase5/patch_scores.npz", scores=S)
    info = {"ms_patch_call": ms_patch, "ms_full_image_call": ms_full, "tau_fallback": tau,
            "tile_level_val": tile_auc_val, "image_level_val_maxpool": ranking(meta["defect"][va], S[va].max(1)),
            "image_level_train_oof_maxpool": ranking(meta["defect"][tr], img_tr), "init": init_weights()[0]}
    (ROOT / "results/phase5/patch_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["cache", "train", "score"])
    {"cache": build_cache, "train": train_all, "score": score_all}[ap.parse_args().what]()
