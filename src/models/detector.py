"""CNN wrapped in the shared Detector interface, with Grad-CAM heatmaps (approximate, NOT a mask)."""
import torch
import torch.nn.functional as F

from src.models.base import Detector
from src.models.nets import Net


class CNNDetector(Detector):
    def __init__(self, arch: str, state_dict_path, threshold: float, temperature: float = 1.0, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Net(arch, pretrained=False).to(self.device).eval()
        self.net.load_state_dict(torch.load(state_dict_path, map_location=self.device))
        self.threshold, self.temperature = threshold, temperature

    def logits(self, x):
        return self.net(x.to(self.device)) / self.temperature

    @torch.no_grad()
    def score(self, x):
        return torch.sigmoid(self.logits(x)).cpu()

    def heatmap(self, x):
        """Grad-CAM on the last conv block: which regions raised the defect logit. (N,H,W) in [0,1]."""
        x = x.to(self.device)
        with torch.no_grad():
            feats = self.net.features(self.net.norm(x))
        feats.requires_grad_(True)  # grad w.r.t. the features only: also works for frozen backbones
        with torch.enable_grad():
            self.net.head(feats).sum().backward()
            w = feats.grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * feats).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / cam.flatten(1).max(1).values.clamp_min(1e-8).view(-1, 1, 1)
        self.net.zero_grad(set_to_none=True)
        return cam.detach().cpu()
