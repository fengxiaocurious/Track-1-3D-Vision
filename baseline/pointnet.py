"""
From-scratch PointNet classifier for the Track 1 (modest) baseline.

Implements the original PointNet architecture (Qi et al. 2017) without
its input/feature transformation T-Nets -- with proper rotation
augmentation those modules add little. No external point cloud library
is used.

Input:  (B, N, 3) float -- N is variable across batches at inference.
Output: (B, num_classes) logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SharedMLP(nn.Module):
    """Per-point MLP, implemented as 1D convolutions with kernel size 1."""

    def __init__(self, channels: list[int]):
        super().__init__()
        layers = []
        for in_c, out_c in zip(channels[:-1], channels[1:]):
            layers += [
                nn.Conv1d(in_c, out_c, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_c),
                nn.ReLU(inplace=True),
            ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, N)
        return self.net(x)


class PointNetCls(nn.Module):
    def __init__(self, num_classes: int = 40):
        super().__init__()
        self.point_encoder = SharedMLP([3, 64, 64, 64, 128, 1024])
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        # points: (B, N, 3) -> transpose to (B, 3, N) for Conv1d
        x = points.transpose(1, 2).contiguous()
        x = self.point_encoder(x)              # (B, 1024, N)
        x = torch.amax(x, dim=2)               # (B, 1024) -- the symmetric function
        return self.classifier(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = PointNetCls(num_classes=40)
    print(f"trainable parameters: {count_params(m):,}")
