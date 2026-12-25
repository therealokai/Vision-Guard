"""CNNs. Every net takes [0,1] input and normalizes internally (attack surface = [0,1] pixels).
Output: one logit per image (defect)."""
import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet50, ResNet18_Weights, ResNet50_Weights

from src.utils import ROOT, load_config

PRE = load_config(ROOT / "configs/preprocess.yaml")


class Normalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(PRE["normalize"]["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(PRE["normalize"]["std"]).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def small_cnn():
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.MaxPool2d(2))
    features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 128), block(128, 128))
    return features, nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, 1))


def resnet(depth, train_mode, pretrained=True):
    """train_mode: frozen (head only) | partial (layer4 + head) | full.
    pretrained=False when a checkpoint will be loaded anyway (no ImageNet download at service start)."""
    if depth == 18:
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    else:
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    features = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
    trainable = {"frozen": [], "partial": [m.layer4], "full": [features]}[train_mode]
    for p in features.parameters():
        p.requires_grad = False
    for mod in trainable:
        for p in mod.parameters():
            p.requires_grad = True
    head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(m.fc.in_features, 1))
    return features, head


class Net(nn.Module):
    def __init__(self, arch: str, pretrained: bool = True):
        super().__init__()
        self.arch = arch
        self.norm = Normalize()
        if arch == "scratch":
            self.features, self.head = small_cnn()
        else:  # e.g. r18_frozen, r50_frozen, r18_partial, r18_full
            depth, mode = arch.split("_")
            self.features, self.head = resnet(int(depth[1:]), mode, pretrained)

    def forward(self, x):
        return self.head(self.features(self.norm(x))).squeeze(1)

    def train(self, mode=True):
        super().train(mode)
        # frozen BN layers stay in eval mode so ImageNet statistics are not overwritten
        for m in self.features.modules():
            if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
                m.eval()
        return self
