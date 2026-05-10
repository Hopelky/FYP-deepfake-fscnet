from __future__ import annotations
"""中文注释：频域基线模型，使用轻量级 CNN 做二分类。"""

import torch.nn as nn


class ConvBlock(nn.Module):
    """中文注释：基础卷积块，结构为 Conv2d + BatchNorm2d + ReLU。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class FrequencyModel(nn.Module):
    """中文注释：适用于 1x224x224 频域输入的小型 CNN 基线模型。"""

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.block1 = ConvBlock(1, 16)
        self.block2 = ConvBlock(16, 32)
        self.block3 = ConvBlock(32, 64)
        self.block4 = ConvBlock(64, 128)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(128, 1)

    def forward(self, x):
        """中文注释：前向传播输出单个 logit。"""
        x = self.block1(x)
        x = self.pool(x)

        x = self.block2(x)
        x = self.pool(x)

        x = self.block3(x)
        x = self.pool(x)

        x = self.block4(x)

        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x
