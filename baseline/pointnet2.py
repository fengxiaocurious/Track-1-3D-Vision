"""
From-scratch PointNet++ (SSG) classifier for the Track 1 (modest) baseline.

Pure PyTorch -- NO pointnet2_ops, NO torch_points3d, NO openpoints, NO
external CUDA kernels. Furthest Point Sampling, ball-query and grouping
are implemented in plain PyTorch tensor operations and live in this
file. Slower than the optimised CUDA version, but legal under the
project's library restrictions.

Architecture (Qi et al., NeurIPS 2017, SSG variant):

    Input (B, N, 3)
    SA1: FPS to 512 centroids, ball-query r=0.2, K=32, MLP [64, 64, 128]
    SA2: FPS to 128 centroids, ball-query r=0.4, K=64, MLP [128, 128, 256]
    SA3: global pool over remaining 128 points, MLP [256, 512, 1024]
    head: 1024 -> 512 -> 256 -> 40 with BN + Dropout(0.4)

Parameter count is around 1.5M -- well under the 3M project budget.
"""

from __future__ import annotations

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# Sampling and grouping primitives                                            #
# --------------------------------------------------------------------------- #
def furthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Pick `npoint` points greedily by farthest-distance.

    Args:
        xyz: (B, N, 3) input point coordinates
        npoint: number of points to select
    Returns:
        (B, npoint) long indices into the N axis
    """
    B, N, _ = xyz.shape
    device = xyz.device
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.full((B, N), 1e10, device=device)
    # random first seed per batch element -> avoids deterministic bias
    farthest = torch.randint(0, N, (B,), device=device, dtype=torch.long)
    batch_idx = torch.arange(B, device=device, dtype=torch.long)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_idx, farthest, :].unsqueeze(1)        # (B, 1, 3)
        dist = ((xyz - centroid) ** 2).sum(dim=-1)                  # (B, N)
        distance = torch.minimum(distance, dist)
        farthest = distance.argmax(dim=-1)
    return centroids


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather along axis 1 of `points` using a batched index tensor.

    Args:
        points: (B, N, C)
        idx:    (B, *) any number of trailing axes
    Returns:
        (B, *, C)
    """
    B = points.shape[0]
    view_shape = [1] * idx.dim()
    view_shape[0] = B
    expand_shape = list(idx.shape)
    expand_shape[0] = -1
    batch_indices = torch.arange(B, device=points.device).view(view_shape).expand(*idx.shape)
    return points[batch_indices, idx, :]


def ball_query(radius: float, nsample: int,
               xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """For each centroid in `new_xyz`, find up to `nsample` neighbours within `radius`.

    Falls back to the centroid itself (i.e. picks the same index repeatedly)
    if a centroid has no neighbours within the ball.

    Args:
        radius:  ball radius in input coordinates
        nsample: max number of neighbours per centroid
        xyz:     (B, N, 3) all points
        new_xyz: (B, S, 3) centroids
    Returns:
        (B, S, nsample) long indices into the N axis
    """
    B, S, _ = new_xyz.shape
    N = xyz.shape[1]
    sqrdist = torch.cdist(new_xyz, xyz) ** 2                        # (B, S, N)
    group_idx = torch.arange(N, device=xyz.device).view(1, 1, N).expand(B, S, N).clone()
    group_idx[sqrdist > radius ** 2] = N                            # mark out-of-ball as "infinity"
    group_idx, _ = group_idx.sort(dim=-1)
    group_idx = group_idx[:, :, :nsample]
    # any masked-as-N entry left -> replace with the first valid neighbour
    first = group_idx[:, :, :1].expand(-1, -1, nsample)
    group_idx = torch.where(group_idx == N, first, group_idx)
    return group_idx


# --------------------------------------------------------------------------- #
# Set Abstraction layers                                                      #
# --------------------------------------------------------------------------- #
class SetAbstraction(nn.Module):
    """Per-region SA: FPS sample -> ball-query group -> shared MLP -> max-pool."""

    def __init__(self, npoint: int, radius: float, nsample: int,
                 in_channel: int, mlp: list[int]):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        layers = []
        last = in_channel + 3                                       # +3 for relative xyz
        for c in mlp:
            layers += [
                nn.Conv2d(last, c, kernel_size=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
            ]
            last = c
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz: torch.Tensor, points: torch.Tensor | None):
        """xyz: (B, N, 3); points: (B, N, C) or None.

        Returns new_xyz: (B, S, 3); new_points: (B, S, mlp[-1]).
        """
        # 1. sample S centroids via FPS
        new_xyz_idx = furthest_point_sample(xyz, self.npoint)
        new_xyz = index_points(xyz, new_xyz_idx)                    # (B, S, 3)
        # 2. group K neighbours per centroid
        group_idx = ball_query(self.radius, self.nsample, xyz, new_xyz)  # (B, S, K)
        grouped_xyz = index_points(xyz, group_idx) - new_xyz.unsqueeze(2)  # (B, S, K, 3) relative
        if points is not None:
            grouped_points = index_points(points, group_idx)        # (B, S, K, C)
            grouped = torch.cat([grouped_xyz, grouped_points], dim=-1)
        else:
            grouped = grouped_xyz
        # 3. shared MLP + max-pool over K
        grouped = grouped.permute(0, 3, 1, 2).contiguous()          # (B, C+3, S, K)
        new_points = self.mlp(grouped)                              # (B, mlp[-1], S, K)
        new_points = torch.amax(new_points, dim=-1)                 # (B, mlp[-1], S)
        new_points = new_points.transpose(1, 2).contiguous()        # (B, S, mlp[-1])
        return new_xyz, new_points


class GlobalSetAbstraction(nn.Module):
    """Final SA: pool over ALL remaining points -> single global feature vector."""

    def __init__(self, in_channel: int, mlp: list[int]):
        super().__init__()
        layers = []
        last = in_channel + 3
        for c in mlp:
            layers += [
                nn.Conv1d(last, c, kernel_size=1, bias=False),
                nn.BatchNorm1d(c),
                nn.ReLU(inplace=True),
            ]
            last = c
        self.mlp = nn.Sequential(*layers)
        self.out_channel = mlp[-1]

    def forward(self, xyz: torch.Tensor, points: torch.Tensor | None) -> torch.Tensor:
        if points is not None:
            x = torch.cat([xyz, points], dim=-1)
        else:
            x = xyz
        x = x.transpose(1, 2).contiguous()                          # (B, C+3, N)
        x = self.mlp(x)                                             # (B, mlp[-1], N)
        return torch.amax(x, dim=-1)                                # (B, mlp[-1])


# --------------------------------------------------------------------------- #
# Full classifier                                                             #
# --------------------------------------------------------------------------- #
class PointNet2Cls(nn.Module):
    def __init__(self, num_classes: int = 40, dropout: float = 0.4):
        super().__init__()
        self.sa1 = SetAbstraction(npoint=512, radius=0.2, nsample=32,
                                  in_channel=0,   mlp=[64, 64, 128])
        self.sa2 = SetAbstraction(npoint=128, radius=0.4, nsample=64,
                                  in_channel=128, mlp=[128, 128, 256])
        self.sa3 = GlobalSetAbstraction(in_channel=256, mlp=[256, 512, 1024])
        self.classifier = nn.Sequential(
            nn.Linear(self.sa3.out_channel, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        l1_xyz, l1_pts = self.sa1(xyz, None)
        l2_xyz, l2_pts = self.sa2(l1_xyz, l1_pts)
        global_feat = self.sa3(l2_xyz, l2_pts)
        return self.classifier(global_feat)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = PointNet2Cls(num_classes=40)
    print(f"trainable parameters: {count_params(m):,}")
    # forward sanity check
    x = torch.randn(2, 1024, 3)
    y = m(x)
    print(f"output shape: {tuple(y.shape)}  (expected (2, 40))")
