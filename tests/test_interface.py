import numpy as np
import torch

from src.models.base import Detector


class Brightness(Detector):  # dummy model: brighter image = more "defective"
    def score(self, x):
        return x.mean(dim=(1, 2, 3))

    def heatmap(self, x):
        return x.mean(dim=1)


def test_dummy_through_interface():
    m = Brightness()
    dark, bright = np.zeros((32, 32, 3), np.float32), np.ones((32, 32, 3), np.float32)
    assert m.predict(dark)["label"] == "normal"
    out = m.predict(bright)
    assert out["label"] == "defective" and out["score"] == 1.0
    assert out["heatmap"].shape == (32, 32)


def test_rejects_wrong_pixel_scale():
    try:
        Brightness().predict(np.full((8, 8, 3), 255, np.float32))
    except AssertionError:
        return
    raise AssertionError("0-255 input should be rejected")
