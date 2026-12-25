"""The one interface every model uses (classical, CNN, defended, service).

Pixel convention: images are float32 in [0, 1], shape (H, W, 3) for predict()
or (N, 3, H, W) tensors for score(). Any mean/std normalization happens INSIDE
score(), so attacks and the service both see the same [0, 1] pipeline.
"""
import numpy as np
import torch


class Detector:
    threshold: float = 0.5

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """(N,3,H,W) in [0,1] -> (N,) defect probability."""
        raise NotImplementedError

    def heatmap(self, x: torch.Tensor):
        """Optional (N,H,W) map in [0,1]; None if the model has none."""
        return None

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> dict:
        assert image.ndim == 3 and image.shape[2] == 3, "expected (H, W, 3)"
        assert image.min() >= 0 and image.max() <= 1, "pixels must be in [0, 1]"
        x = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()[None]
        score = float(self.score(x)[0])
        hm = self.heatmap(x)
        return {
            "score": score,
            "label": "defective" if score >= self.threshold else "normal",
            "heatmap": None if hm is None else hm[0].cpu().numpy(),
        }
