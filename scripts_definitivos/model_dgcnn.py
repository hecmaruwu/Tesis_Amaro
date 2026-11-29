#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model_dgcnn.py  --  ARQUITECTURA SIN CAMBIOS.

Las definiciones de abajo están copiadas textualmente de train_dgcnn_classic_only_fixed_v9_patch_v2.py
(líneas indicadas en cada bloque). No editar a mano: regenerar con tools/extract_models.py.
tests/test_models_verbatim.py comprueba que el AST de cada definición es idéntico al original.
"""
import math
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- knn  (train_dgcnn_classic_only_fixed_v9_patch_v2.py:428-466)
def knn(x: torch.Tensor, k: int, chunk_size: int = 0) -> torch.Tensor:
    """
    x: [B, C, N]
    return idx: [B, N, k]

    Chunk-safe real:
      - queries por bloques M, pero distancia contra TODO N
      - nunca mezcla dims

    Distancia:
      ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q^T x
    """
    assert x.dim() == 3, f"x debe ser [B,C,N], got {tuple(x.shape)}"
    B, C, N = x.shape
    k = int(k)
    if k <= 0:
        raise ValueError("k debe ser > 0")
    k = min(k, N)

    xx = (x ** 2).sum(dim=1)  # [B, N]

    chunk_size = int(chunk_size or 0)
    if chunk_size <= 0 or chunk_size >= N:
        qx = torch.bmm(x.transpose(2, 1), x)                  # [B, N, N]
        dist = xx.unsqueeze(2) + xx.unsqueeze(1) - 2.0 * qx   # [B, N, N]
        idx = dist.topk(k=k, dim=-1, largest=False, sorted=False).indices
        return idx

    idx_chunks: List[torch.Tensor] = []
    for s in range(0, N, chunk_size):
        e = min(N, s + chunk_size)
        q = x[:, :, s:e]                         # [B, C, M]
        qq = (q ** 2).sum(dim=1)                 # [B, M]
        qx = torch.bmm(q.transpose(2, 1), x)     # [B, M, N]
        dist = qq.unsqueeze(2) + xx.unsqueeze(1) - 2.0 * qx
        idx = dist.topk(k=k, dim=-1, largest=False, sorted=False).indices
        idx_chunks.append(idx)

    return torch.cat(idx_chunks, dim=1)  # [B, N, k]


# ---- get_graph_feature  (train_dgcnn_classic_only_fixed_v9_patch_v2.py:469-494)
def get_graph_feature(
    x: torch.Tensor,
    k: int = 20,
    idx: Optional[torch.Tensor] = None,
    knn_chunk_size: int = 0,
) -> torch.Tensor:
    """
    x: [B, C, N]
    return: [B, 2C, N, k] = concat(x_j - x_i, x_i)
    """
    B, C, N = x.shape
    if idx is None:
        idx = knn(x, k=int(k), chunk_size=int(knn_chunk_size))  # [B,N,k]
    k = int(idx.shape[-1])

    device = x.device
    idx_base = torch.arange(B, device=device).view(B, 1, 1) * N
    idx = (idx + idx_base).reshape(-1)

    x_t = x.transpose(2, 1).contiguous()        # [B,N,C]
    feat = x_t.reshape(B * N, C)[idx, :]        # [B*N*k, C]
    feat = feat.view(B, N, k, C)                # [B,N,k,C]

    x_i = x_t.view(B, N, 1, C).expand(-1, -1, k, -1)
    edge = torch.cat((feat - x_i, x_i), dim=3)  # [B,N,k,2C]
    return edge.permute(0, 3, 1, 2).contiguous()  # [B,2C,N,k]


# ---- EdgeConvBlock  (train_dgcnn_classic_only_fixed_v9_patch_v2.py:497-511)
class EdgeConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.do = nn.Dropout(p=float(dropout)) if float(dropout) > 0 else nn.Identity()

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        y = self.net(e)
        y = self.do(y)
        y = torch.max(y, dim=-1).values  # [B, out_ch, N]
        return y


# ---- DGCNN_Seg  (train_dgcnn_classic_only_fixed_v9_patch_v2.py:514-583)
class DGCNN_Seg(nn.Module):
    """
    Input:  xyz [B,N,3]
    Output: logits [B,N,C]
    """
    def __init__(
        self,
        num_classes: int,
        k: int = 20,
        emb_dims: int = 1024,
        dropout: float = 0.5,
        knn_chunk_size: int = 0,
    ):
        super().__init__()
        self.k = int(k)
        self.knn_chunk_size = int(knn_chunk_size)
        self.emb_dims = int(emb_dims)
        self.dropout = float(dropout)

        # EdgeConv stacks (arquitectura intacta)
        self.ec1 = EdgeConvBlock(6,   64,  dropout=0.0)  # 2*3
        self.ec2 = EdgeConvBlock(128, 64,  dropout=0.0)  # 2*64
        self.ec3 = EdgeConvBlock(128, 128, dropout=0.0)  # 2*64
        self.ec4 = EdgeConvBlock(256, 256, dropout=0.0)  # 2*128

        self.fuse = nn.Sequential(
            nn.Conv1d(64 + 64 + 128 + 256, self.emb_dims, kernel_size=1, bias=False),
            nn.BatchNorm1d(self.emb_dims),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.head = nn.Sequential(
            nn.Conv1d(self.emb_dims + (64 + 64 + 128 + 256), 512, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(p=self.dropout),

            nn.Conv1d(512, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(p=self.dropout),

            nn.Conv1d(256, num_classes, 1, bias=True),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        # xyz: [B,N,3] -> x: [B,3,N]
        x = xyz.permute(0, 2, 1).contiguous()

        e1 = get_graph_feature(x,  k=self.k, knn_chunk_size=self.knn_chunk_size)  # [B,6,N,k]
        x1 = self.ec1(e1)  # [B,64,N]

        e2 = get_graph_feature(x1, k=self.k, knn_chunk_size=self.knn_chunk_size)  # [B,128,N,k]
        x2 = self.ec2(e2)  # [B,64,N]

        e3 = get_graph_feature(x2, k=self.k, knn_chunk_size=self.knn_chunk_size)  # [B,128,N,k]
        x3 = self.ec3(e3)  # [B,128,N]

        e4 = get_graph_feature(x3, k=self.k, knn_chunk_size=self.knn_chunk_size)  # [B,256,N,k]
        x4 = self.ec4(e4)  # [B,256,N]

        x_cat = torch.cat((x1, x2, x3, x4), dim=1)   # [B,512,N]
        f = self.fuse(x_cat)                         # [B,emb,N]

        g = torch.max(f, dim=2, keepdim=True).values # [B,emb,1]
        g = g.expand(-1, -1, x_cat.size(2))          # [B,emb,N]

        h = torch.cat((x_cat, g), dim=1)             # [B,512+emb,N]
        logits = self.head(h)                        # [B,C,N]
        return logits.permute(0, 2, 1).contiguous()  # [B,N,C]
