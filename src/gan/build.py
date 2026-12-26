"""Phase 2 data pipeline: extract TRAIN defect patches -> train DCGAN -> generate -> audit -> composite.

python -m src.gan.build --subset pcb1 --levels 25 50 100
Per level L (GAN sees only that level's training defects):
  results/phase2/gan_L{L}/{generator.pt, discriminator.pt, losses.json, loss_curves.png, audit.json, grid.png}
  data/synth/{subset}_L{L}.npz  (X uint8 N,H,W,3 ; M uint8 N,H,W ; y=1)  -- training asset only
"""
import argparse
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.data.cache import load
from src.gan.dcgan import Z, G, train
from src.utils import ROOT

P = 64                 # patch side at 384 px input
MIN_SIDE = 4           # ignore specks smaller than 4 px
SYNTH_PER_REAL = 2     # pre-registered ratio
GAN_ITERS = 6000


def extract(subset, level):
    """Patches (N,4,64,64) in [-1,1] centred on each mask component of the level's TRAIN defects,
    plus component centres (y, x) used later to place synthetic defects on plausible board locations."""
    X, y, ids, M = load(subset, "train", f"splits/{subset}_train_defect_{level}.txt")
    X, M = X[y == 1].permute(0, 2, 3, 1).numpy(), M[y == 1].numpy()
    H, W = M.shape[1:]
    patches, centres, max_area = [], [], 0
    for src_i, (img, m) in enumerate(zip(X, M)):
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
        for k in range(1, n):
            x0, y0, w, h, area = st[k]
            side = max(w, h)
            if side < MIN_SIDE:
                continue
            win = max(P, int(np.ceil(side * 1.25)))      # big defects: larger window, resized to 64
            cy, cx = y0 + h // 2, x0 + w // 2
            t, l = int(np.clip(cy - win // 2, 0, H - win)), int(np.clip(cx - win // 2, 0, W - win))
            rgb = cv2.resize(img[t:t + win, l:l + win], (P, P), interpolation=cv2.INTER_AREA)
            mk = cv2.resize(m[t:t + win, l:l + win], (P, P), interpolation=cv2.INTER_NEAREST)
            patches.append(np.concatenate([rgb / 127.5 - 1, mk[..., None] * 2.0 - 1], -1))
            centres.append((src_i, cy, cx)); max_area = max(max_area, int(mk.sum()))
    t = torch.tensor(np.stack(patches), dtype=torch.float32).permute(0, 3, 1, 2)
    gray = np.stack([cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in X]).astype(np.float32)
    return t, np.array(centres), max_area, int(len(X)), gray


def dihedral(x):
    return torch.cat([torch.rot90(f, k, (2, 3)) for f in (x, x.flip(3)) for k in range(4)])


def nn_dist(a, b, chunk=256):
    """Mean squared distance per element from each row of a to its nearest row of b."""
    a, b = a.flatten(1).cuda(), b.flatten(1).cuda()
    out = []
    for i in range(0, len(a), chunk):
        out.append((torch.cdist(a[i:i + chunk], b) ** 2 / a.shape[1]).min(1).values.cpu())
    return torch.cat(out)


def audit(real, fake, max_area):
    """Automated checks. Returns keep-mask + numbers for the audit report."""
    area = ((fake[:, 3] > 0).flatten(1).sum(1)).numpy()
    ok_mask = (area >= MIN_SIDE ** 2 // 2) & (area <= max_area * 1.5)
    # memorization: NN distance to any real patch (incl. flips/rotations, which D saw) vs the real-to-real
    # NN distance between DIFFERENT real patches; below its 5th percentile = too close = discard
    rd = dihedral(real)
    n = len(real)
    rr = []
    for i in range(n):
        others = torch.cat([rd[j::n] for j in range(n) if j != i])  # all dihedral copies of other patches
        rr.append(nn_dist(real[i:i + 1], others)[0])
    rr = torch.stack(rr)
    mem_thr = float(np.percentile(rr.numpy(), 5))
    fr = nn_dist(fake, rd)
    ok_mem = (fr >= mem_thr).numpy()
    # near-duplicate generated samples (partial mode collapse): greedily keep a sample only if it is not
    # closer than mem_thr to an already-kept sample
    f = fake.flatten(1).cuda()
    d_ff = (torch.cdist(f, f) ** 2 / f.shape[1]).cpu()
    ok_dup = np.zeros(len(fake), bool)
    kept_idx = []
    for i in range(len(fake)):
        if not (ok_mask[i] and ok_mem[i]):
            continue
        if not kept_idx or float(d_ff[i, kept_idx].min()) >= mem_thr:
            ok_dup[i] = True; kept_idx.append(i)
    # diversity: mean pairwise distance within set (mode collapse -> much lower than real)
    def div(x):
        x = x[:500].flatten(1).cuda()
        d = torch.cdist(x, x) ** 2 / x.shape[1]
        return float(d.sum() / (len(x) * (len(x) - 1)))
    return ok_dup, {
        "n_generated": len(fake), "pass_mask_check": int(ok_mask.sum()), "pass_memorization_check": int(ok_mem.sum()),
        "pass_duplicate_check": int(ok_dup.sum()), "kept": int(ok_dup.sum()), "memorization_threshold": mem_thr,
        "real_to_real_nn_median": float(rr.median()), "fake_to_real_nn_median": float(fr.median()),
        "diversity_real": div(real), "diversity_fake": div(fake),
    }


def to_img(p):
    """(4,64,64) [-1,1] -> RGB uint8, mask bool."""
    rgb = ((p[:3].permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    return rgb, p[3].numpy() > 0


def align(src_gray, dst_gray):
    """Map points from a source board to a destination board. Boards are the same design, shot at 0 or
    180 degrees with small shifts: try both rotations, phase-correlate, keep the better response.
    Returns f(y, x) -> (y, x) on the destination and the correlation response."""
    H, W = src_gray.shape
    win = cv2.createHanningWindow((W, H), cv2.CV_32F)
    best = None
    for rot in (0, 180):
        d = dst_gray if rot == 0 else dst_gray[::-1, ::-1].copy()
        # copies: cv2.phaseCorrelate (OpenCV 5) overwrites its input arrays in place
        (dx, dy), resp = cv2.phaseCorrelate(src_gray.copy(), d.copy(), win)
        if best is None or resp > best[0]:
            best = (resp, rot, dx, dy)
    resp, rot, dx, dy = best
    def f(y, x):
        y2, x2 = y + dy, x + dx                     # position on the (possibly rotated) destination
        return (H - 1 - y2, W - 1 - x2) if rot == 180 else (y2, x2)
    return f, resp


def composite(fake_kept, centres, src_gray, subset, n_out, seed):
    """Alpha-blend generated defect pixels (soft mask) onto random TRAIN normal boards, at the location
    where a real training defect sits, transferred to the normal board by alignment (align()).
    Only mask pixels are pasted; the patch's own background is discarded."""
    rng = np.random.default_rng(seed)
    X, y, _, _ = load(subset, "train")
    normals = X[y == 0].permute(0, 2, 3, 1).numpy()
    H, W = normals.shape[1:3]
    outX, outM, resps = [], [], []
    for k in range(n_out):
        bg = normals[rng.integers(len(normals))].copy()
        rgb, m = to_img(fake_kept[rng.integers(len(fake_kept))])
        src_i, sy, sx_ = centres[rng.integers(len(centres))]
        f, resp = align(src_gray[src_i], cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY).astype(np.float32))
        resps.append(resp)
        cy, cx = (np.array(f(sy, sx_)) + rng.integers(-4, 5, 2)).astype(int)
        t, l = int(np.clip(cy - P // 2, 0, H - P)), int(np.clip(cx - P // 2, 0, W - P))
        alpha = cv2.GaussianBlur(m.astype(np.float32), (5, 5), 0)[..., None]
        roi = bg[t:t + P, l:l + P].astype(np.float32)
        bg[t:t + P, l:l + P] = (alpha * rgb + (1 - alpha) * roi).round().astype(np.uint8)
        full = np.zeros((H, W), np.uint8); full[t:t + P, l:l + P] = m
        outX.append(bg); outM.append(full)
    return np.stack(outX), np.stack(outM), float(np.median(resps))


def grid(real, fake, keep, path, title):
    fig, ax = plt.subplots(6, 12, figsize=(18, 9.5))
    for i, a in enumerate(ax.flat):
        a.axis("off")
        if i < 24:
            src, lab, col = real[i % len(real)], "real", "black"
        else:
            j = i - 24
            src, lab, col = fake[j], f"#{j} {'keep' if keep[j] else 'DROP'}", "green" if keep[j] else "red"
        rgb, m = to_img(src)
        a.imshow(rgb)
        if m.any():
            a.contour(m, levels=[0.5], colors="yellow", linewidths=0.7)
        a.set_title(lab, fontsize=7, color=col)
    fig.suptitle(title + " — rows 1-2: real TRAIN patches; rows 3-6: generated (yellow = generated mask)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=75); plt.close(fig)


def build(subset, level, n_gen=2000):
    out = ROOT / (f"results/phase2/gan_L{level}" if subset == "pcb1" else f"results/extra/{subset}/gan_L{level}")
    real, centres, max_area, n_imgs, src_gray = extract(subset, level)
    hist = train(real, out, iters=GAN_ITERS)
    g = G().cuda(); g.load_state_dict(torch.load(out / "generator.pt")); g.eval()
    torch.manual_seed(1)
    with torch.no_grad():
        fake = torch.cat([g(torch.randn(500, Z, device="cuda")).cpu() for _ in range(n_gen // 500)])
    keep, rep = audit(real, fake, max_area)
    rep.update({"level": level, "n_real_defect_images": n_imgs, "n_real_patches": len(real),
                "gan_train_time_s": hist["train_time_s"], "final_d_real": hist["d_real"][-1], "final_d_fake": hist["d_fake"][-1]})
    grid(real, fake[:48], keep[:48].tolist(), out / "grid.png", f"{subset} GAN, {level}% training defects")
    n_out = SYNTH_PER_REAL * n_imgs
    sx, sm, resp = composite(fake[torch.from_numpy(keep)], centres, src_gray, subset, n_out, seed=level)
    (ROOT / "data/synth").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / f"data/synth/{subset}_L{level}.npz", X=sx, M=sm)
    rep["n_composited"] = n_out
    rep["alignment_median_response"] = resp
    (out / "audit.json").write_text(json.dumps(rep, indent=2))
    # composite examples for the audit report
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for i, a in enumerate(ax.flat):
        a.imshow(sx[i]); a.contour(sm[i], levels=[0.5], colors="yellow", linewidths=0.8); a.axis("off")
    fig.suptitle(f"Composited synthetic defects ({level}% level); yellow = synthetic mask"); fig.tight_layout()
    fig.savefig(out / "composites.png", dpi=70); plt.close(fig)
    print(json.dumps(rep))
    return rep


# ---------------------------------------------------------------------------------------------------------------
# STRICT variant (sensitivity analysis, 2026-12-26), pre-specified after two visual reviews found invisible defects,
# rotated pins and type/location mismatches. Differences from build():
#  (1) GAN retrained WITHOUT 90-degree rotations in DiffAugment (rotations leaked into the generator);
#  (2) visibility: colour contrast between mask pixels and a 4-px ring around the mask must be >= the 5th
#      percentile of the same statistic on REAL training patches;
#  (3) each kept sample is pasted where its nearest real patch (identity or horizontal flip) sits, so defect type,
#      background and board location agree.
# Same data, iterations, seeds, audit and synthetic ratio. Results are validation-only (test used once in Step 9).

def visibility(p):
    """(N,4,64,64) [-1,1] -> contrast (0-255 RGB distance) between mean colour inside the mask and a 4-px ring."""
    out = []
    for x in p:
        rgb, m = to_img(x)
        if m.sum() == 0:
            out.append(0.0); continue
        ring = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~m
        if ring.sum() == 0:
            out.append(0.0); continue
        out.append(float(np.linalg.norm(rgb[m].astype(float).mean(0) - rgb[ring].astype(float).mean(0))))
    return np.array(out)


def composite_matched(fake_kept, match_idx, centres, src_gray, subset, n_out, seed):
    """Like composite(), but sample j is pasted at the location of ITS matched real defect (match_idx[j])."""
    rng = np.random.default_rng(seed)
    X, y, _, _ = load(subset, "train")
    normals = X[y == 0].permute(0, 2, 3, 1).numpy()
    H, W = normals.shape[1:3]
    outX, outM, resps = [], [], []
    for k in range(n_out):
        bg = normals[rng.integers(len(normals))].copy()
        j = rng.integers(len(fake_kept))
        rgb, m = to_img(fake_kept[j])
        src_i, sy, sx_ = centres[match_idx[j]]
        f, resp = align(src_gray[src_i], cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY).astype(np.float32))
        resps.append(resp)
        cy, cx = (np.array(f(sy, sx_)) + rng.integers(-4, 5, 2)).astype(int)
        t, l = int(np.clip(cy - P // 2, 0, H - P)), int(np.clip(cx - P // 2, 0, W - P))
        alpha = cv2.GaussianBlur(m.astype(np.float32), (5, 5), 0)[..., None]
        roi = bg[t:t + P, l:l + P].astype(np.float32)
        bg[t:t + P, l:l + P] = (alpha * rgb + (1 - alpha) * roi).round().astype(np.uint8)
        full = np.zeros((H, W), np.uint8); full[t:t + P, l:l + P] = m
        outX.append(bg); outM.append(full)
    return np.stack(outX), np.stack(outM), float(np.median(resps))


def build_strict(subset, level, n_gen=2000):
    out = ROOT / f"results/phase2/gan_L{level}_strict"
    real, centres, max_area, n_imgs, src_gray = extract(subset, level)
    hist = train(real, out, iters=GAN_ITERS, rot=False)
    g = G().cuda(); g.load_state_dict(torch.load(out / "generator.pt")); g.eval()
    torch.manual_seed(1)
    with torch.no_grad():
        fake = torch.cat([g(torch.randn(500, Z, device="cuda")).cpu() for _ in range(n_gen // 500)])
    keep, rep = audit(real, fake, max_area)
    vis_thr = float(np.percentile(visibility(real), 5))
    ok_vis = visibility(fake) >= vis_thr
    keep2 = keep & ok_vis
    kf = fake[torch.from_numpy(keep2)]
    n = len(real); cand = torch.cat([real, real.flip(3)])          # identity or horizontal flip only
    a, b = kf.flatten(1).cuda(), cand.flatten(1).cuda()
    nn = torch.cat([torch.cdist(a[i:i + 256], b).argmin(1).cpu() for i in range(0, len(a), 256)]).numpy()
    flipped, ridx = nn // n, nn % n
    fixed = torch.stack([x.flip(2) if f else x for x, f in zip(kf, flipped)])
    n_out = SYNTH_PER_REAL * n_imgs
    sx, sm, resp = composite_matched(fixed, ridx, centres, src_gray, subset, n_out, seed=level)
    np.savez_compressed(ROOT / f"data/synth/{subset}_L{level}_strict.npz", X=sx, M=sm)
    rep.update({"level": level, "rot_aug": False, "gan_train_time_s": hist["train_time_s"], "visibility_threshold": vis_thr,
                "removed_by_visibility": int((keep & ~ok_vis).sum()), "kept_strict": int(keep2.sum()),
                "n_composited": n_out, "alignment_median_response": resp, "n_real_patches": n})
    (out / "audit.json").write_text(json.dumps(rep, indent=2))
    grid(real, fake[:48], keep2[:48].tolist(), out / "grid.png", f"{subset} STRICT GAN, {level}% training defects")
    fig, ax = plt.subplots(2, 4, figsize=(20, 10))
    for i, a_ in enumerate(ax.flat):
        a_.imshow(sx[i]); a_.contour(sm[i], levels=[0.5], colors="yellow", linewidths=0.8); a_.axis("off")
    fig.suptitle(f"STRICT composites ({level}% level); yellow = synthetic mask"); fig.tight_layout()
    fig.savefig(out / "composites.png", dpi=80); plt.close(fig)
    print(json.dumps({k: rep[k] for k in ("level", "kept", "removed_by_visibility", "kept_strict", "alignment_median_response")}))
    return rep

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="pcb1")
    ap.add_argument("--levels", nargs="+", type=int, default=[25, 50, 100])
    ap.add_argument("--strict", action="store_true", help="sensitivity variant (reuses the trained GANs)")
    a = ap.parse_args()
    for L in a.levels:
        build_strict(a.subset, L) if a.strict else build(a.subset, L)
