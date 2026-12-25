"""Classical baseline: HOG (grayscale 128x128) + HSV colour histogram -> StandardScaler -> RBF SVM.

python -m src.models.classical configs/phase1/svm.yaml --seed 0
SVM training is deterministic, so the 3 seeds give identical results (reported as std 0, not hidden).
Score = sigmoid(SVM decision value), so it plugs into the same threshold/metrics code.
"""
import argparse
import pickle
import time

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.cache import load
from src.metrics import choose_threshold, full_report, ranking
from src.models.base import Detector
from src.utils import ROOT, load_config, save_run, set_seed

def hog(gray: np.ndarray, cell=8, bins=9) -> np.ndarray:
    """Dalal-Triggs HOG (unsigned 0-180 deg, 8x8 cells, 2x2-cell blocks, stride 1 cell, L2-Hys).
    OpenCV 5 moved HOGDescriptor to contrib, so it is implemented here. 128x128 input -> 8100 dims."""
    g = gray.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180
    h, w = g.shape
    cy, cx = h // cell, w // cell
    b = (ang / (180 / bins)).astype(int) % bins
    # per-pixel cell index * bins + bin, then one bincount = all cell histograms
    cell_id = (np.arange(h)[:, None] // cell) * cx + (np.arange(w)[None, :] // cell)
    hist = np.bincount((cell_id * bins + b).ravel(), weights=mag.ravel(), minlength=cy * cx * bins)
    hist = hist.reshape(cy, cx, bins)
    blocks = np.concatenate([hist[:-1, :-1], hist[1:, :-1], hist[:-1, 1:], hist[1:, 1:]], axis=-1)
    blocks = blocks / np.sqrt((blocks ** 2).sum(-1, keepdims=True) + 1e-6)
    blocks = np.minimum(blocks, 0.2)
    blocks = blocks / np.sqrt((blocks ** 2).sum(-1, keepdims=True) + 1e-6)
    return blocks.ravel().astype(np.float32)


def features(X_uint8: np.ndarray) -> np.ndarray:
    """X: (N,H,W,3) uint8 RGB at preprocess size -> (N, 8100 + 48)."""
    out = []
    for im in X_uint8:
        small = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA)
        h = hog(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
        hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
        hist = np.concatenate([cv2.calcHist([hsv], [c], None, [16], [0, 256 if c else 180]).ravel() for c in range(3)])
        out.append(np.concatenate([h, hist / hist.sum() * 3]))
    return np.stack(out).astype(np.float32)


def to_hwc(X: torch.Tensor) -> np.ndarray:
    return X.permute(0, 2, 3, 1).numpy()


class SVMDetector(Detector):
    def __init__(self, pipe, threshold):
        self.pipe, self.threshold = pipe, threshold

    def score(self, x):  # x (N,3,H,W) float [0,1]
        f = features((x.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8))
        return torch.sigmoid(torch.from_numpy(self.pipe.decision_function(f)).float())


def run(cfg, seed):
    set_seed(seed)
    Xtr, ytr, _, _ = load(cfg["subset"], "train", cfg.get("train_defect_ids"))
    Xva, yva, ids_va, _ = load(cfg["subset"], "val")
    t0 = time.perf_counter()
    Ftr, Fva = features(to_hwc(Xtr)), features(to_hwc(Xva))
    best = None
    for C in cfg["C_grid"]:  # tuned on validation PR-AUC
        pipe = make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", class_weight="balanced", random_state=seed))
        pipe.fit(Ftr, ytr.numpy())
        s = 1 / (1 + np.exp(-pipe.decision_function(Fva)))
        pr = ranking(yva.numpy(), s)["pr_auc"]
        if best is None or pr > best[0]:
            best = (pr, C, pipe, s)
    train_time = time.perf_counter() - t0
    _, C, pipe, s = best
    t = choose_threshold(yva.numpy(), s)
    det = SVMDetector(pipe, t)
    xs = Xva[:50].float() / 255
    t1 = time.perf_counter()
    for i in range(len(xs)):
        det.score(xs[i:i + 1])
    ms = (time.perf_counter() - t1) * 1000 / len(xs)
    metrics = {"split": "val", "chosen_C": C, **full_report(yva.numpy(), s, t),
               "ops": {"train_time_s": train_time, "params_total": int(pipe[-1].support_vectors_.size + Ftr.shape[1] * 2),
                       "params_trainable": None, "infer_ms_per_image": ms, "device": "cpu",
                       "train_peak_gpu_mb": 0, "infer_peak_gpu_mb": 0,
                       "n_train": len(Xtr), "n_train_defect": int(ytr.sum())}}
    out = save_run(ROOT / "results" / cfg["experiment"] / cfg["name"] / f"seed{seed}", {**cfg, "seed": seed}, metrics)
    (out / "model.pkl").write_bytes(pickle.dumps(pipe))
    pd.DataFrame({"image": ids_va, "y": yva.numpy().astype(int), "score": s}).to_csv(out / "val_scores.csv", index=False)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    m = run(load_config(a.config), a.seed)
    print(f"svm seed{a.seed}: C={m['chosen_C']} recall {m['recall']:.3f} FRR {m['false_reject_rate']:.3f} "
          f"AUROC {m['auroc']:.3f} PR-AUC {m['pr_auc']:.3f}")
