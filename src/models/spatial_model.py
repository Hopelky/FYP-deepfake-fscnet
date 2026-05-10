from __future__ import annotations
"""中文注释：空间域基线模型，当前使用 ResNet18 做二分类。"""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18_backbone(pretrained: bool = True) -> nn.Module:
    """中文注释：构建 ResNet18，并把最后全连接层替换成单输出。"""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)
    return model


class SpatialModel(nn.Module):
    """中文注释：对空间域分类模型做一层简单封装，便于后续替换骨干网络。"""
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = build_resnet18_backbone(pretrained=pretrained)

    def forward(self, x):
        """中文注释：前向传播，输出二分类 logits。"""
        return self.backbone(x)
