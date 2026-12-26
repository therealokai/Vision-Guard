"""Resize every image once to configs/preprocess.yaml size and cache as uint8 .npy (memmap-able).

python -m src.data.cache --subsets pcb1   ->  data/cache/<subset>_<H>.npy, <subset>_<H>_mask.npy
Row order = data/index_<subset>.csv.
"""
import argparse

import cv2
import numpy as np
import pandas as pd
import torch

from src.utils import ROOT, load_config

PRE = load_config(ROOT / "configs/preprocess.yaml")
VISA = ROOT / "data/raw/VisA"


def preprocess(rgb_uint8: np.ndarray) -> np.ndarray:
    """The ONE resize used everywhere (training cache and service). uint8 HxWx3 RGB -> uint8 resized."""
    h, w = PRE["size"]
    return cv2.resize(rgb_uint8, (w, h), interpolation=cv2.INTER_AREA)


def read_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot decode {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def cache_paths(subset):
    h = PRE["size"][0]
    return ROOT / f"data/cache/{subset}_{h}.npy", ROOT / f"data/cache/{subset}_{h}_mask.npy"


def build(subset: str) -> None:
    idx = pd.read_csv(ROOT / f"data/index_{subset}.csv").fillna({"mask": ""})
    h, w = PRE["size"]
    ip, mp = cache_paths(subset)
    ip.parent.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(ip, "w+", np.uint8, (len(idx), h, w, 3))
    M = np.lib.format.open_memmap(mp, "w+", np.uint8, (len(idx), h, w))
    for i, r in enumerate(idx.itertuples()):
        X[i] = preprocess(read_rgb(VISA / r.image))
        if r.mask:
            m = cv2.imread(str(VISA / r.mask), cv2.IMREAD_GRAYSCALE)
            M[i] = (cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    X.flush(); M.flush()


def load(subset: str, split: str, ids_file=None):
    """-> (X uint8 tensor N,3,H,W, y float tensor N, ids list, masks uint8 tensor N,H,W).
    ids_file: optional extra filter (e.g. scarcity subset of train defects; normals are always kept)."""
    idx = pd.read_csv(ROOT / f"data/index_{subset}.csv")
    keep = set((ROOT / f"splits/{subset}_{split}.txt").read_text().split())
    if ids_file:
        allowed = set((ROOT / ids_file).read_text().split())
        keep = {i for i in keep if "/Normal/" in i or i in allowed}
    rows = np.array([i for i, im in enumerate(idx.image) if im in keep])
    ip, mp = cache_paths(subset)
    X = torch.from_numpy(np.load(ip, mmap_mode="r")[rows]).permute(0, 3, 1, 2).contiguous()
    M = torch.from_numpy(np.load(mp, mmap_mode="r")[rows])
    y = torch.tensor(idx.defect.values[rows], dtype=torch.float32)
    return X, y, idx.image.values[rows].tolist(), M


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["pcb1"])
    for s in ap.parse_args().subsets:
        build(s)
        print(s, "cached", cache_paths(s))
