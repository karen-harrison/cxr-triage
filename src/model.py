"""DenseNet-121 model, optionally initialized from TorchXRayVision weights."""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import LABELS


def build_model(pretrained_xrv: bool = False) -> nn.Module:
    """Return a DenseNet-121 with a fresh classifier head for our LABELS."""
    if pretrained_xrv:
        import torchxrayvision as xrv

        backbone = xrv.models.DenseNet(weights="densenet121-res224-nih")
        in_features = backbone.classifier.in_features
        backbone.classifier = nn.Linear(in_features, len(LABELS))
        return backbone

    from torchvision.models import DenseNet121_Weights, densenet121

    net = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    net.classifier = nn.Linear(net.classifier.in_features, len(LABELS))
    return net


def load_weights(model: nn.Module, path) -> nn.Module:
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model
