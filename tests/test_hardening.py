"""Hardening review (Phase 4): training, attacks and service must share ONE preprocessing and pixel scale."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.attacks.pipeline import Pipeline
from src.data.cache import VISA, cache_paths, preprocess, read_rgb
from src.utils import ROOT

pytestmark = pytest.mark.skipif(not cache_paths("pcb1")[0].exists(), reason="needs data cache")


def test_training_cache_equals_service_preprocessing():
    idx = pd.read_csv(ROOT / "data/index_pcb1.csv")
    X = np.load(cache_paths("pcb1")[0], mmap_mode="r")
    for i in (0, 500, len(idx) - 1):
        assert np.array_equal(X[i], preprocess(read_rgb(VISA / idx.image[i])))


def test_attack_resize_matches_service_resize():
    idx = pd.read_csv(ROOT / "data/index_pcb1.csv")
    img = read_rgb(VISA / idx.image[3])
    p = Pipeline(torch.nn.Identity(), img.shape[:2])
    out = p.resize(torch.from_numpy(img).permute(2, 0, 1)[None].float())[0].permute(1, 2, 0).numpy()
    assert np.abs(np.round(out) - preprocess(img)).max() <= 1  # <= 1 grey level (rounding only)


def test_uint8_rounding_keeps_budget():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (8, 8, 3)) / 255
    for e in (1, 2, 4, 8):
        adv = np.clip(x + rng.uniform(-e, e, x.shape) / 255, 0, 1)
        q = np.round(adv * 255) / 255
        assert np.abs(q - x).max() <= e / 255 + 1e-9
