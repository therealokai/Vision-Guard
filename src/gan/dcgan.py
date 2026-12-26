"""DCGAN for 64x64 defect patches with 4 channels (RGB + defect mask), values in [-1, 1].

Discriminator uses spectral norm and sees differentiable augmentation (DiffAugment: random dihedral,
translation, brightness/contrast on RGB) on BOTH real and fake, the standard fix for GANs trained on
very few images (Zhao et al., 2020). Generator and discriminator are saved separately.
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as SN

Z = 128


class G(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        # upsample + 3x3 conv instead of ConvTranspose2d: transposed convs gave checkerboard artifacts
        # in the first audit (Odena et al., 2016, "Deconvolution and checkerboard artifacts")
        def up(i, o):
            return [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(i, o, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(o), nn.ReLU(True)]
        self.net = nn.Sequential(
            nn.ConvTranspose2d(Z, ch * 8, 4, 1, 0, bias=False), nn.BatchNorm2d(ch * 8), nn.ReLU(True),  # 4
            *up(ch * 8, ch * 4), *up(ch * 4, ch * 2), *up(ch * 2, ch), *up(ch, ch // 2),                # 8..64
            nn.Conv2d(ch // 2, 4, 3, 1, 1), nn.Tanh())

    def forward(self, z):
        return self.net(z.view(-1, Z, 1, 1))


class D(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        def down(i, o):
            return [SN(nn.Conv2d(i, o, 4, 2, 1)), nn.LeakyReLU(0.2, True)]
        self.net = nn.Sequential(*down(4, ch), *down(ch, ch * 2), *down(ch * 2, ch * 4), *down(ch * 4, ch * 8),
                                 SN(nn.Conv2d(ch * 8, 1, 4, 1, 0)))

    def forward(self, x):
        return self.net(x).view(-1)


def diffaug(x, rot=True):
    """Same random transform family for real and fake. x (N,4,64,64) in [-1,1].
    rot=False (strict variant): no 90-degree rotations. Rotations applied with p=1 'leak' into the generator
    (Karras et al. 2020, ADA), which produced horizontal pins in the original GANs (visual review)."""
    n = x.shape[0]
    if rot:
        x = torch.rot90(x, int(torch.randint(4, (1,))), (2, 3))
    if torch.rand(1) < 0.5:
        x = x.flip(3)
    rgb, m = x[:, :3], x[:, 3:]
    rgb = rgb + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.4                         # brightness
    mean = rgb.mean(dim=(1, 2, 3), keepdim=True)
    rgb = (rgb - mean) * (torch.rand(n, 1, 1, 1, device=x.device) * 0.5 + 0.75) + mean        # contrast
    x = torch.cat([rgb, m], 1)
    s = 8                                                                                       # translation <= 8 px
    x = F.pad(x, (s, s, s, s), mode="reflect")
    i, j = np.random.randint(0, 2 * s + 1, 2)
    return x[:, :, i:i + 64, j:j + 64]


def train(patches: torch.Tensor, out_dir, iters=6000, bs=64, seed=0, dev="cuda", rot=True) -> dict:
    """patches: (N,4,64,64) float in [-1,1]. Saves generator.pt, discriminator.pt, losses.json, loss plot."""
    torch.manual_seed(seed); np.random.seed(seed)
    g, d = G().to(dev), D().to(dev)
    og = torch.optim.Adam(g.parameters(), 2e-4, betas=(0.5, 0.999))
    od = torch.optim.Adam(d.parameters(), 2e-4, betas=(0.5, 0.999))
    real_all = patches.to(dev)
    fixed_z = torch.randn(64, Z, device=dev)
    hist = {"it": [], "d_loss": [], "g_loss": [], "d_real": [], "d_fake": []}
    t0 = time.perf_counter()
    for it in range(iters):
        real = real_all[torch.randint(len(real_all), (bs,), device=dev)]
        fake = g(torch.randn(bs, Z, device=dev))
        lr_, lf_ = d(diffaug(real, rot)), d(diffaug(fake.detach(), rot))
        ld = F.softplus(-lr_).mean() + F.softplus(lf_).mean()          # non-saturating GAN loss
        od.zero_grad(set_to_none=True); ld.backward(); od.step()
        lg = F.softplus(-d(diffaug(fake, rot))).mean()
        og.zero_grad(set_to_none=True); lg.backward(); og.step()
        if it % 50 == 0:
            hist["it"].append(it); hist["d_loss"].append(ld.item()); hist["g_loss"].append(lg.item())
            hist["d_real"].append(torch.sigmoid(lr_).mean().item()); hist["d_fake"].append(torch.sigmoid(lf_).mean().item())
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(g.state_dict(), out_dir / "generator.pt")
    torch.save(d.state_dict(), out_dir / "discriminator.pt")
    hist["train_time_s"] = time.perf_counter() - t0
    hist["n_patches"], hist["iters"], hist["seed"], hist["rot_aug"] = len(patches), iters, seed, rot
    (out_dir / "losses.json").write_text(json.dumps(hist))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(hist["it"], hist["d_loss"], label="D loss"); ax[0].plot(hist["it"], hist["g_loss"], label="G loss")
    ax[0].set_xlabel("iteration"); ax[0].legend(); ax[0].set_title("Losses")
    ax[1].plot(hist["it"], hist["d_real"], label="D(real)"); ax[1].plot(hist["it"], hist["d_fake"], label="D(fake)")
    ax[1].set_xlabel("iteration"); ax[1].legend(); ax[1].set_ylim(0, 1); ax[1].set_title("Discriminator outputs (augmented)")
    fig.tight_layout(); fig.savefig(out_dir / "loss_curves.png", dpi=80); plt.close(fig)
    g.eval()
    with torch.no_grad():
        torch.save(g(fixed_z).cpu(), out_dir / "fixed_samples.pt")
    return hist
