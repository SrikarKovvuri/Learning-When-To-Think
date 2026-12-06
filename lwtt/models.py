"""Frozen ResNet-18 encoder and three independently parameterized bird heads."""
import hashlib
import random

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .common import ROOT

EXITS = ("early", "middle", "final")
DIMS = (128, 256, 512)
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


def deterministic(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def state_hash(module):
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class FrozenEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        torch.hub.set_dir(str(ROOT / "cache/torch"))
        self.backbone = resnet18(weights=WEIGHTS if pretrained else None)
        self.backbone.fc = nn.Identity()
        self.backbone.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # Even a parent module calling train() cannot update backbone BN statistics.
        return super().train(False)

    def forward(self, images):
        b = self.backbone
        with torch.no_grad():
            x = b.maxpool(b.relu(b.bn1(b.conv1(images))))
            x = b.layer2(b.layer1(x))
            early = b.avgpool(x).flatten(1)
            x = b.layer3(x)
            middle = b.avgpool(x).flatten(1)
            x = b.layer4(x)
            final = b.avgpool(x).flatten(1)
        return early, middle, final


class BirdHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(dim, 1) for dim in DIMS])

    def forward(self, features):
        return torch.cat([head(x) for head, x in zip(self.heads, features, strict=True)], dim=1)


def predictions(logits):
    return (logits >= 0).to(torch.int64)


def confidence(logits):
    return torch.sigmoid(torch.abs(logits))
