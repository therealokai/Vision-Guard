"""Load a frozen model version from models/registry/<version>/ and turn scores into PASS / FAIL / REFER."""
import json
from dataclasses import dataclass

import numpy as np
import torch

from src.data.cache import preprocess
from src.models.detector import CNNDetector
from src.hf_models import ensure
from src.utils import ROOT, load_config


@dataclass
class LoadedModel:
    version: str
    card: dict
    det: CNNDetector

    @property
    def products(self):
        return self.card["products"]

    @property
    def band(self):
        """(t_low, t_high) on the calibrated probability. Versions without a REFER band: t_low = t_high."""
        if "refer_band" in self.card:
            return self.card["refer_band"]["t_low"], self.card["refer_band"]["t_high"]
        t = self.calibrated(self.card["threshold"])
        return t, t

    def calibrated(self, raw_p):
        T = self.card.get("temperature", 1.0)
        raw_p = float(np.clip(raw_p, 1e-12, 1 - 1e-12))
        return float(1 / (1 + np.exp(-np.log(raw_p / (1 - raw_p)) / T)))

    def verdict(self, p_cal):
        lo, hi = self.band
        return "PASS" if p_cal < lo else ("FAIL" if p_cal >= hi else "REFER")

    def infer(self, rgb_uint8: np.ndarray) -> dict:
        """Full service inference on a full-resolution uint8 RGB image (same preprocessing as training)."""
        x = torch.from_numpy(preprocess(rgb_uint8)).permute(2, 0, 1)[None].float() / 255
        raw = float(self.det.score(x)[0])
        p = self.calibrated(raw)
        hm = self.det.heatmap(x)  # None for models without one (SVM)
        return {"raw_score": raw, "score": p, "verdict": self.verdict(p), "heatmap": None if hm is None else hm[0].numpy(),
                "input_384": (x[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)}


def versions() -> list[str]:
    return sorted(p.parent.name for p in (ROOT / "models/registry").glob("*/model.json"))


def load(version: str | None = None, device=None) -> LoadedModel:
    cfg = load_config(ROOT / "configs/service.yaml")
    version = version or cfg["active_version"]
    d = ROOT / "models/registry" / version
    if not (d / "model.json").exists():
        print(f"WARNING: registry version {version} not found, falling back to {cfg['fallback_version']}", flush=True)
        version = cfg["fallback_version"]; d = ROOT / "models/registry" / version
    card = json.loads((d / "model.json").read_text())
    pre = load_config(d / "preprocess.yaml")
    assert pre == load_config(ROOT / "configs/preprocess.yaml"), "registry preprocessing differs from the code's preprocessing"
    # weights: in the registry folder, or (Phase 1 models) the trained checkpoint the card points at.
    # Downloaded from Hugging Face if missing; the hash must match the card in git (also guards the SVM pickle).
    weights = ensure(ROOT / card["weights"] if "weights" in card else d / "model.pt", card["sha256_model"])
    if card["arch"] == "svm":
        import pickle
        from src.models.classical import SVMDetector
        det = SVMDetector(pickle.loads(weights.read_bytes()), card["threshold"])
    else:
        det = CNNDetector(card["arch"], weights, card["threshold"], temperature=1.0, device=device)
    return LoadedModel(version, card, det)
