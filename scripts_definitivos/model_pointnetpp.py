#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model_pointnetpp.py  --  ARQUITECTURA SIN CAMBIOS.

Las definiciones de abajo están copiadas textualmente de pointnetpp_classic_final_v1_patch_v2.py
(líneas indicadas en cada bloque). No editar a mano: regenerar con tools/extract_models.py.
tests/test_models_verbatim.py comprueba que el AST de cada definición es idéntico al original.
"""
import math
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- square_distance  (pointnetpp_classic_final_v1_patch_v2.py:672-684)
@torch.no_grad()
def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """
    src: [B, N, 3]
    dst: [B, M, 3]
    return: [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2.0 * torch.matmul(src, dst.transpose(1, 2))
    dist += torch.sum(src ** 2, dim=-1, keepdim=True)
    dist += torch.sum(dst ** 2, dim=-1).unsqueeze(1)
    return dist


# ---- index_points  (pointnetpp_classic_final_v1_patch_v2.py:687-702)
def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    points: [B, N, C]
    idx: [B, S] o [B, S, K]
    """
    B = points.shape[0]
    device = points.device

    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)

    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1

    batch_indices = torch.arange(B, dtype=torch.long, device=device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx, :]


# ---- farthest_point_sample  (pointnetpp_classic_final_v1_patch_v2.py:705-728)
@torch.no_grad()
def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """
    xyz: [B, N, 3]
    return idx: [B, npoint]
    """
    device = xyz.device
    B, N, _ = xyz.shape
    npoint = min(int(npoint), int(N))

    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.full((B, N), 1e10, device=device)
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_indices = torch.arange(B, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, dim=-1)[1]

    return centroids


# ---- query_ball_point  (pointnetpp_classic_final_v1_patch_v2.py:731-752)
@torch.no_grad()
def query_ball_point(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """
    xyz: [B, N, 3]
    new_xyz: [B, S, 3]
    return group_idx: [B, S, nsample]
    """
    device = xyz.device
    B, N, _ = xyz.shape
    _, S, _ = new_xyz.shape

    sqrdists = square_distance(new_xyz, xyz)  # [B,S,N]
    group_idx = torch.arange(N, device=device).view(1, 1, N).repeat(B, S, 1)
    group_idx[sqrdists > radius * radius] = N

    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]

    first = group_idx[:, :, 0].view(B, S, 1).repeat(1, 1, nsample)
    mask = group_idx == N
    group_idx[mask] = first[mask]

    return group_idx


# ---- sample_and_group  (pointnetpp_classic_final_v1_patch_v2.py:755-785)
def sample_and_group(
    npoint: int,
    radius: float,
    nsample: int,
    xyz: torch.Tensor,
    points: Optional[torch.Tensor],
):
    """
    xyz: [B, N, 3]
    points: [B, N, D] o None

    returns:
      new_xyz: [B, S, 3]
      new_points: [B, S, nsample, 3+D]
    """
    B, N, C = xyz.shape
    S = min(int(npoint), int(N))

    fps_idx = farthest_point_sample(xyz, S)          # [B,S]
    new_xyz = index_points(xyz, fps_idx)             # [B,S,3]
    idx = query_ball_point(radius, nsample, xyz, new_xyz)  # [B,S,K]
    grouped_xyz = index_points(xyz, idx)             # [B,S,K,3]
    grouped_xyz_norm = grouped_xyz - new_xyz.unsqueeze(2)

    if points is not None:
        grouped_points = index_points(points, idx)   # [B,S,K,D]
        new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1)
    else:
        new_points = grouped_xyz_norm

    return new_xyz, new_points


# ---- sample_and_group_all  (pointnetpp_classic_final_v1_patch_v2.py:788-805)
def sample_and_group_all(xyz: torch.Tensor, points: Optional[torch.Tensor]):
    """
    Grupo global
    xyz: [B,N,3]
    points: [B,N,D] o None
    """
    device = xyz.device
    B, N, C = xyz.shape

    new_xyz = torch.zeros(B, 1, C, device=device)
    grouped_xyz = xyz.view(B, 1, N, C)

    if points is not None:
        new_points = torch.cat([grouped_xyz, points.view(B, 1, N, -1)], dim=-1)
    else:
        new_points = grouped_xyz

    return new_xyz, new_points


# ---- three_nn  (pointnetpp_classic_final_v1_patch_v2.py:808-820)
@torch.no_grad()
def three_nn(xyz1: torch.Tensor, xyz2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    xyz1: [B, N, 3] target
    xyz2: [B, S, 3] source
    returns:
      dist: [B, N, 3]
      idx:  [B, N, 3]
    """
    dists = square_distance(xyz1, xyz2)  # [B,N,S]
    dist, idx = torch.topk(dists, k=3, dim=-1, largest=False, sorted=False)
    dist = torch.clamp(dist, min=1e-10)
    return dist, idx


# ---- three_interpolate  (pointnetpp_classic_final_v1_patch_v2.py:823-834)
def three_interpolate(points: torch.Tensor, idx: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
    """
    points: [B, S, C]
    idx: [B, N, 3]
    dist: [B, N, 3]
    return: [B, N, C]
    """
    dist_recip = 1.0 / dist
    norm = torch.sum(dist_recip, dim=2, keepdim=True)
    weight = dist_recip / norm
    interpolated = torch.sum(index_points(points, idx) * weight.unsqueeze(-1), dim=2)
    return interpolated


# ---- SharedMLP2d  (pointnetpp_classic_final_v1_patch_v2.py:840-858)
class SharedMLP2d(nn.Module):
    """
    MLP compartido sobre tensores [B, C, S, K]
    implementado como Conv2d 1x1 + BN + ReLU.
    """
    def __init__(self, channels: List[int], use_bn: bool = True):
        super().__init__()
        layers = []
        for i in range(len(channels) - 1):
            cin = int(channels[i])
            cout = int(channels[i + 1])
            layers.append(nn.Conv2d(cin, cout, kernel_size=1, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---- SharedMLP1d  (pointnetpp_classic_final_v1_patch_v2.py:861-879)
class SharedMLP1d(nn.Module):
    """
    MLP compartido sobre tensores [B, C, N]
    implementado como Conv1d 1x1 + BN + ReLU.
    """
    def __init__(self, channels: List[int], use_bn: bool = True):
        super().__init__()
        layers = []
        for i in range(len(channels) - 1):
            cin = int(channels[i])
            cout = int(channels[i + 1])
            layers.append(nn.Conv1d(cin, cout, kernel_size=1, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm1d(cout))
            layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---- PointNetSetAbstraction  (pointnetpp_classic_final_v1_patch_v2.py:882-941)
class PointNetSetAbstraction(nn.Module):
    """
    SA single-scale grouping.

    Inputs:
      xyz:    [B, N, 3]
      points: [B, N, D] or None

    Outputs:
      new_xyz:    [B, S, 3]
      new_points: [B, S, D_out]
    """
    def __init__(
        self,
        npoint: Optional[int],
        radius: Optional[float],
        nsample: Optional[int],
        in_channel: int,
        mlp: List[int],
        group_all: bool = False,
        use_bn: bool = True,
    ):
        super().__init__()
        self.npoint = None if npoint is None else int(npoint)
        self.radius = None if radius is None else float(radius)
        self.nsample = None if nsample is None else int(nsample)
        self.group_all = bool(group_all)

        mlp_channels = [int(in_channel)] + [int(x) for x in mlp]
        self.mlp = SharedMLP2d(mlp_channels, use_bn=use_bn)

    def forward(
        self,
        xyz: torch.Tensor,
        points: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        xyz: [B, N, 3]
        points: [B, N, D] or None
        """
        if self.group_all:
            new_xyz, new_points = sample_and_group_all(xyz, points)   # [B,1,3], [B,1,N,3+D]
        else:
            assert self.npoint is not None
            assert self.radius is not None
            assert self.nsample is not None
            new_xyz, new_points = sample_and_group(
                self.npoint, self.radius, self.nsample, xyz, points
            )  # [B,S,3], [B,S,K,3+D]

        # [B,S,K,C] -> [B,C,S,K]
        new_points = new_points.permute(0, 3, 1, 2).contiguous()

        # MLP + max pool en vecinos
        new_points = self.mlp(new_points)                  # [B,C',S,K]
        new_points = torch.max(new_points, dim=-1)[0]      # [B,C',S]

        # devolver como [B,S,C']
        new_points = new_points.transpose(1, 2).contiguous()
        return new_xyz, new_points


# ---- PointNetFeaturePropagation  (pointnetpp_classic_final_v1_patch_v2.py:944-987)
class PointNetFeaturePropagation(nn.Module):
    """
    FP block para interpolar features desde un nivel coarse a uno finer.

    Inputs:
      xyz1: [B, N, 3]  -> target (más fino)
      xyz2: [B, S, 3]  -> source (más grueso)
      points1: [B, N, D1] or None
      points2: [B, S, D2]

    Output:
      new_points: [B, N, D_out]
    """
    def __init__(self, in_channel: int, mlp: List[int], use_bn: bool = True):
        super().__init__()
        mlp_channels = [int(in_channel)] + [int(x) for x in mlp]
        self.mlp = SharedMLP1d(mlp_channels, use_bn=use_bn)

    def forward(
        self,
        xyz1: torch.Tensor,
        xyz2: torch.Tensor,
        points1: Optional[torch.Tensor],
        points2: torch.Tensor,
    ) -> torch.Tensor:
        B, N, _ = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)   # [B,N,D2]
        else:
            dist, idx = three_nn(xyz1, xyz2)                # [B,N,3], [B,N,3]
            interpolated_points = three_interpolate(points2, idx, dist)  # [B,N,D2]

        if points1 is not None:
            new_points = torch.cat([points1, interpolated_points], dim=-1)  # [B,N,D1+D2]
        else:
            new_points = interpolated_points

        # [B,N,C] -> [B,C,N]
        new_points = new_points.transpose(1, 2).contiguous()
        new_points = self.mlp(new_points)
        new_points = new_points.transpose(1, 2).contiguous()  # [B,N,C']
        return new_points


# ---- PointNetPP_Seg  (pointnetpp_classic_final_v1_patch_v2.py:993-1123)
class PointNetPP_Seg(nn.Module):
    """
    PointNet++ single-scale grouping, adaptado para segmentación punto a punto.

    Entrada:
      xyz: [B, N, 3]

    Salida:
      logits: [B, N, C]
    """
    def __init__(
        self,
        num_classes: int,
        sa1_npoint: int = 1024,
        sa1_radius: float = 0.10,
        sa1_nsample: int = 32,
        sa2_npoint: int = 256,
        sa2_radius: float = 0.20,
        sa2_nsample: int = 32,
        sa3_npoint: int = 64,
        sa3_radius: float = 0.40,
        sa3_nsample: int = 32,
        sa1_mlp: Tuple[int, ...] = (64, 64, 128),
        sa2_mlp: Tuple[int, ...] = (128, 128, 256),
        sa3_mlp: Tuple[int, ...] = (256, 256, 512),
        global_mlp: Tuple[int, ...] = (512, 512, 1024),
        fp3_mlp: Tuple[int, ...] = (256, 256),
        fp2_mlp: Tuple[int, ...] = (256, 256),
        fp1_mlp: Tuple[int, ...] = (256, 128),
        cls_mlp: Tuple[int, ...] = (128, 128),
        dropout: float = 0.5,
        use_bn: bool = True,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.dropout_p = float(dropout)

        # No hay features extra aparte de xyz.
        # sample_and_group concatena grouped_xyz_norm => in_channel = 3 + D_prev
        self.sa1 = PointNetSetAbstraction(
            npoint=sa1_npoint,
            radius=sa1_radius,
            nsample=sa1_nsample,
            in_channel=3,
            mlp=list(sa1_mlp),
            group_all=False,
            use_bn=use_bn,
        )

        self.sa2 = PointNetSetAbstraction(
            npoint=sa2_npoint,
            radius=sa2_radius,
            nsample=sa2_nsample,
            in_channel=3 + int(sa1_mlp[-1]),
            mlp=list(sa2_mlp),
            group_all=False,
            use_bn=use_bn,
        )

        self.sa3 = PointNetSetAbstraction(
            npoint=sa3_npoint,
            radius=sa3_radius,
            nsample=sa3_nsample,
            in_channel=3 + int(sa2_mlp[-1]),
            mlp=list(sa3_mlp),
            group_all=False,
            use_bn=use_bn,
        )

        self.sa4 = PointNetSetAbstraction(
            npoint=None,
            radius=None,
            nsample=None,
            in_channel=3 + int(sa3_mlp[-1]),
            mlp=list(global_mlp),
            group_all=True,
            use_bn=use_bn,
        )

        # FP: concat features coarse interpoladas + features skip
        self.fp4 = PointNetFeaturePropagation(
            in_channel=int(global_mlp[-1]) + int(sa3_mlp[-1]),
            mlp=list(fp3_mlp),
            use_bn=use_bn,
        )
        self.fp3 = PointNetFeaturePropagation(
            in_channel=int(fp3_mlp[-1]) + int(sa2_mlp[-1]),
            mlp=list(fp2_mlp),
            use_bn=use_bn,
        )
        self.fp2 = PointNetFeaturePropagation(
            in_channel=int(fp2_mlp[-1]) + int(sa1_mlp[-1]),
            mlp=list(fp1_mlp),
            use_bn=use_bn,
        )
        self.fp1 = PointNetFeaturePropagation(
            in_channel=int(fp1_mlp[-1]),
            mlp=list(cls_mlp),
            use_bn=use_bn,
        )

        self.classifier = nn.Sequential(
            nn.Conv1d(int(cls_mlp[-1]), int(cls_mlp[-1]), kernel_size=1, bias=not use_bn),
            nn.BatchNorm1d(int(cls_mlp[-1])) if use_bn else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout_p),
            nn.Conv1d(int(cls_mlp[-1]), int(num_classes), kernel_size=1, bias=True),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        xyz: [B, N, 3]
        return logits: [B, N, C]
        """
        xyz0 = xyz
        points0 = None

        xyz1, points1 = self.sa1(xyz0, points0)   # [B,S1,3], [B,S1,C1]
        xyz2, points2 = self.sa2(xyz1, points1)   # [B,S2,3], [B,S2,C2]
        xyz3, points3 = self.sa3(xyz2, points2)   # [B,S3,3], [B,S3,C3]
        xyz4, points4 = self.sa4(xyz3, points3)   # [B,1,3],  [B,1,C4]

        points3_fp = self.fp4(xyz3, xyz4, points3, points4)  # [B,S3,*]
        points2_fp = self.fp3(xyz2, xyz3, points2, points3_fp)
        points1_fp = self.fp2(xyz1, xyz2, points1, points2_fp)
        points0_fp = self.fp1(xyz0, xyz1, None, points1_fp)   # [B,N,Cf]

        x = points0_fp.transpose(1, 2).contiguous()           # [B,Cf,N]
        logits = self.classifier(x)                           # [B,C,N]
        logits = logits.transpose(1, 2).contiguous()          # [B,N,C]
        return logits
