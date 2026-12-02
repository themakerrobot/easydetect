# Apache-2.0
"""An image classifier on the detector's backbone: a picture in, one score a class out.

The backbone is the HGNetv2 of ed-s, ed-m or ed-l (the detector's weights,
COCO-trained, are where a classifier starts); the head pools its last stage
and maps it to the classes. Pictures come in as RGB 0-1, the way the detector
reads them.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .hgnetv2 import HGNetv2

#: Per-size settings: the backbone and its last stage's channels. ``use_lab``
#: as the detector of that size has it, so its weights carry over.
SIZE_CFG = {
    "s": {"backbone": "B0", "channels": 1024, "use_lab": True},    # ed-s
    "m": {"backbone": "B2", "channels": 1536, "use_lab": True},    # ed-m
    "l": {"backbone": "B4", "channels": 2048, "use_lab": False},   # ed-l
}
SIZES = tuple(SIZE_CFG)


class ClsNet(nn.Module):
    """``ClsNet(size, num_classes)(x)`` with x ``(B, 3, H, W)`` RGB 0-1 → logits ``(B, C)``."""

    def __init__(self, size: str = "s", num_classes: int = 2, pretrained_backbone: bool = False,
                 dropout: float = 0.2):
        super().__init__()
        if size not in SIZE_CFG:
            raise ValueError(f"size must be one of {SIZES}")
        cfg = SIZE_CFG[size]
        self.size = size
        self.num_classes = num_classes
        self.backbone = HGNetv2(cfg["backbone"], use_lab=cfg["use_lab"], return_idx=[3],
                                freeze_at=-1, freeze_norm=False, pretrained=pretrained_backbone)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(cfg["channels"], num_classes)
        nn.init.trunc_normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """The pooled last stage ``(B, channels)``: what the head reads."""
        return self.pool(self.backbone(x)[-1]).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(self.features(x)))

    def freeze(self, stages: int) -> None:
        """Stop training the stem and the first ``stages`` backbone stages (and
        their batch-norm statistics): with few pictures the low-level features
        are best left as the detector learned them."""
        self.frozen = stages
        for module in self._frozen():
            for p in module.parameters():
                p.requires_grad_(False)
        self.train(self.training)

    def _frozen(self) -> list[nn.Module]:
        n = getattr(self, "frozen", 0)
        return [self.backbone.stem, *self.backbone.stages[:n]] if n else []

    def train(self, mode: bool = True):
        super().train(mode)
        for module in self._frozen():
            module.eval()
        return self

    def load_detector_backbone(self, state_dict: dict) -> int:
        """Start from a detector (or keypoint) checkpoint's backbone; returns
        how many tensors were taken."""
        mine = self.backbone.state_dict()
        taken = {k[len("backbone."):]: v for k, v in state_dict.items()
                 if k.startswith("backbone.") and k[len("backbone."):] in mine
                 and mine[k[len("backbone."):]].shape == v.shape}
        mine.update(taken)
        self.backbone.load_state_dict(mine)
        return len(taken)


class SoftmaxHead(nn.Module):
    """For export: the classifier with its scores turned into probabilities."""

    def __init__(self, net: ClsNet):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).softmax(-1)
