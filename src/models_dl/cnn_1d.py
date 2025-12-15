# src/models_dl/cnn_1d.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class HAR1DCNN(nn.Module):
    """
    简单的一维 CNN，用于 9 通道、长度 128 的 HAR 序列分类（6 类）
    输入形状: (batch_size, 9, 128)
    """

    def __init__(self, num_classes: int = 6):
        super().__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(9, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # 128 -> 64
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # 64 -> 32
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # 32 -> 16
        )

        # 全局平均池化到长度 1
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.fc = nn.Sequential(
            nn.Flatten(),           # (batch_size, 128, 1) -> (batch_size, 128)
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 9, 128)
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.global_pool(x)
        x = self.fc(x)
        return x
