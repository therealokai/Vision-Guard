"""High-resolution review sheets for the human GAN review.

Shows the SAME first 48 generated samples as grid.png (seed 1), each plain and with its mask, plus real reference patches.
Run: python -m src.gan.review_sheets [--strict]  -> results/phase2/gan_L{25,50,100}/review_{real,gen_0,gen_1}.png
"""
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.gan.build import audit, extract, to_img
from src.gan.dcgan import Z, G
from src.utils import ROOT


def sheet(items, labels, path, title):
    cols = 6; rows = int(np.ceil(len(items) / cols))
    fig, ax = plt.subplots(rows, cols * 2, figsize=(cols * 2 * 2.2, rows * 2.4))
    for a in ax.flat:
        a.axis("off")
    for k, (src, lab) in enumerate(zip(items, labels)):
        rgb, m = to_img(src); r, c = divmod(k, cols)
        ax[r, 2 * c].imshow(rgb, interpolation="nearest"); ax[r, 2 * c].set_title(lab, fontsize=10)
        ax[r, 2 * c + 1].imshow(rgb, interpolation="nearest")
        if m.any():
            ax[r, 2 * c + 1].contour(m, levels=[0.5], colors="yellow", linewidths=1)
        ax[r, 2 * c + 1].set_title("+ mask", fontsize=8)
    fig.suptitle(title, fontsize=12); fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def main(suffix=""):
    """suffix="_strict" renders the strict (rotation-free) GANs."""
    for L in (25, 50, 100):
        out = ROOT / f"results/phase2/gan_L{L}{suffix}"
        real, _, max_area, _, _ = extract("pcb1", L)
        g = G().cuda(); g.load_state_dict(torch.load(out / "generator.pt")); g.eval()
        torch.manual_seed(1)  # same seed and first batch as build.py -> identical samples to grid.png
        with torch.no_grad():
            fake = g(torch.randn(500, Z, device="cuda")).cpu()
        keep, _ = audit(real, fake, max_area)
        sheet(real[:24], [f"real {i}" for i in range(24)], out / "review_real.png", f"{L}%: REAL train defect patches (reference)")
        for part in range(2):
            idx = range(part * 24, part * 24 + 24)
            sheet([fake[j] for j in idx], [f"#{j} {'keep' if keep[j] else 'DROP'}" for j in idx],
                  out / f"review_gen_{part}.png", f"{L}%: GENERATED samples #{idx[0]}-#{idx[-1]}")
        print(L, "done")


if __name__ == "__main__":
    import sys
    main("_strict" if "--strict" in sys.argv else "")
