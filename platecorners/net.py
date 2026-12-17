"""The network, in plain PyTorch with torchvision's ResNet-18 layers (no pretrained weights).

A small feature pyramid takes layers 1 to 3 of the ResNet (strides 4, 8, 16) to one map at stride 4. Two heads sit on
it: a centre heat map and eight corner offsets (see decode.py). Any input whose sides are multiples of 16 works.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .decode import OFFSET_SCALE, STRIDE  # noqa: F401  (re-exported for the training code)


def conv(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class PlateNet(nn.Module):
    def __init__(self, width: int = 64):
        super().__init__()
        r = torchvision.models.resnet18(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.l1, self.l2, self.l3 = r.layer1, r.layer2, r.layer3
        self.lat1, self.lat2, self.lat3 = (nn.Conv2d(c, width, 1) for c in (64, 128, 256))
        self.smooth = conv(width, width)
        self.heat = nn.Sequential(conv(width, width), nn.Conv2d(width, 1, 1))
        self.offsets = nn.Sequential(conv(width, width), nn.Conv2d(width, 8, 1))
        nn.init.constant_(self.heat[1].bias, -2.19)           # start from "almost no plate anywhere"
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor, raw: bool = False):
        """image (n, 3, h, w) in 0..1. Returns heat (n, 1, h/4, w/4) in 0..1 and offsets (n, 8, h/4, w/4)."""
        x = (image - self.mean) / self.std
        c1 = self.l1(self.stem(x))
        c2 = self.l2(c1)
        c3 = self.l3(c2)
        p = self.lat3(c3)
        p = self.lat2(c2) + F.interpolate(p, size=c2.shape[-2:], mode="nearest")
        p = self.lat1(c1) + F.interpolate(p, size=c1.shape[-2:], mode="nearest")
        p = self.smooth(p)
        heat = self.heat(p)
        return (heat if raw else torch.sigmoid(heat)), self.offsets(p)


def focal_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CenterNet's penalty-reduced focal loss. `target` is 1 at plate centres and a Gaussian around them."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg_w = (1 - target) ** 4
    pos_loss = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    neg_loss = -(torch.log(1 - p) * p ** 2 * neg_w * (1 - pos)).sum()
    n = pos.sum()
    return (pos_loss + neg_loss) / n.clamp(min=1)


def offset_loss(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """L1 on the corner offsets at the cells next to a plate's centre. `weight` is 0 elsewhere and larger for
    small plates, so that a 2-pixel error on a 12-pixel plate is not lost among the large ones."""
    err = (pred.float() - target).abs().sum(1)
    return (err * weight).sum() / weight.gt(0).sum().clamp(min=1)
