import numpy as np
import torch

from src.models.detector import CNNDetector
from src.models.nets import Net


def test_cnn_detector_interface(tmp_path):
    torch.manual_seed(0)
    p = tmp_path / "m.pt"
    torch.save(Net("scratch").state_dict(), p)
    det = CNNDetector("scratch", p, threshold=0.5, device="cpu")
    out = det.predict(np.random.rand(384, 384, 3).astype(np.float32))
    assert 0 <= out["score"] <= 1 and out["label"] in {"normal", "defective"}
    hm = out["heatmap"]
    assert hm.shape == (384, 384) and hm.min() >= 0 and hm.max() <= 1 + 1e-6
    # temperature scaling keeps the ranking but changes the score
    x = torch.rand(4, 3, 384, 384)
    s1 = det.score(x)
    det.temperature = 2.0
    s2 = det.score(x)
    assert torch.equal(s1.argsort(), s2.argsort())
