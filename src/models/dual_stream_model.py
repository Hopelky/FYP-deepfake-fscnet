from __future__ import annotations
"""中文注释：双流二分类模型，融合空间域特征和频域特征。"""

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ConvBlock(nn.Module):
    """中文注释：基础卷积块，结构为 Conv2d + BatchNorm2d + ReLU。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FrequencyEncoder(nn.Module):
    """中文注释：轻量频域编码器，输入 1 通道 DCT 图像，输出 128 维特征。"""

    def __init__(self) -> None:
        super().__init__()
        self.block1 = ConvBlock(1, 16)
        self.block2 = ConvBlock(16, 32)
        self.block3 = ConvBlock(32, 64)
        self.block4 = ConvBlock(64, 128)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.pool(x)

        x = self.block2(x)
        x = self.pool(x)

        x = self.block3(x)
        x = self.pool(x)

        x = self.block4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return x


class DualStreamModel(nn.Module):
    """中文注释：空间域 ResNet18 分支 + 频域轻量 CNN 分支 + 融合头。"""

    def __init__(self, pretrained: bool = True, freeze_spatial_backbone: bool = True) -> None:
        super().__init__()

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        spatial_backbone = resnet18(weights=weights)
        spatial_feature_dim = spatial_backbone.fc.in_features
        spatial_backbone.fc = nn.Identity()

        self.spatial_encoder = spatial_backbone
        if freeze_spatial_backbone:
            for parameter in self.spatial_encoder.parameters():
                parameter.requires_grad = False
        self.frequency_encoder = FrequencyEncoder()
        self.fusion_head = nn.Sequential(
            nn.Linear(spatial_feature_dim + 128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, 1),
        )

    def forward(self, spatial_x: torch.Tensor, frequency_x: torch.Tensor) -> torch.Tensor:
        """中文注释：接收两路输入，输出单个二分类 logit。"""
        spatial_features = self.spatial_encoder(spatial_x)
        frequency_features = self.frequency_encoder(frequency_x)
        fused_features = torch.cat([spatial_features, frequency_features], dim=1)
        logits = self.fusion_head(fused_features)
        return logits
