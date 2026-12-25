"""Differentiable copy of the service preprocessing, used as the attack surface.

Full-resolution [0,1] image -> exact cv2.INTER_AREA downscale (as two linear maps) -> model logit.
"""
import numpy as np
import torch
import torch.nn as nn

from src.utils import ROOT, load_config

PRE = load_config(ROOT / "configs/preprocess.yaml")


def area_matrix(n_in: int, n_out: int) -> torch.Tensor:
    """(n_out, n_in) weights of an area (box) downscale: output pixel i averages input interval
    [i*s, (i+1)*s), s = n_in/n_out, with fractional weights at the edges (what cv2.INTER_AREA does)."""
    s = n_in / n_out
    A = np.zeros((n_out, n_in), np.float64)
    for i in range(n_out):
        a, b = i * s, (i + 1) * s
        for j in range(int(np.floor(a)), min(int(np.ceil(b)), n_in)):
            A[i, j] = (min(b, j + 1) - max(a, j)) / s
    return torch.tensor(A, dtype=torch.float32)


class Pipeline(nn.Module):
    """x: (N,3,H,W) full-resolution in [0,1] -> logit of the wrapped 384x384 model."""

    def __init__(self, net: nn.Module, in_hw):
        super().__init__()
        h, w = PRE["size"]
        self.net = net
        self.register_buffer("Ah", area_matrix(in_hw[0], h))
        self.register_buffer("Aw", area_matrix(in_hw[1], w))

    def resize(self, x):
        return self.Ah @ x @ self.Aw.T

    def forward(self, x):
        return self.net(self.resize(x))
