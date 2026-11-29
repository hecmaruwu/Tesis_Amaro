#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model_pointnettransformer.py  --  ARQUITECTURA SIN CAMBIOS.

Las definiciones de abajo están copiadas textualmente de pointnettransformer_classic_final_v5_patch_v2.py
(líneas indicadas en cada bloque). No editar a mano: regenerar con tools/extract_models.py.
tests/test_models_verbatim.py comprueba que el AST de cada definición es idéntico al original.
"""
import math
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- _as_fp32  (pointnettransformer_classic_final_v5_patch_v2.py:724-725)
def _as_fp32(x: torch.Tensor) -> torch.Tensor:
    return x.float() if x.dtype != torch.float32 else x


# ---- knn_indices_chunked  (pointnettransformer_classic_final_v5_patch_v2.py:728-770)
@torch.no_grad()
def knn_indices_chunked(q_xyz: torch.Tensor, k_xyz: torch.Tensor, k: int, chunk: int = 2048) -> torch.Tensor:
    """
    kNN desde queries a keys, CHUNKED (FP32).
      q_xyz: [B,Q,3]
      k_xyz: [B,K,3]
    return idx: [B,Q,k]  (idx sobre dimensión K)

    Nota:
    - dist^2 = ||q||^2 + ||k||^2 - 2 q·k
    - chunked en Q para evitar memoria gigante
    """
    q_xyz = _as_fp32(q_xyz)
    k_xyz = _as_fp32(k_xyz)

    B, Q, _ = q_xyz.shape
    _, K, _ = k_xyz.shape
    k = int(k)
    chunk = int(chunk)

    device = q_xyz.device
    idx_out = torch.empty((B, Q, k), dtype=torch.long, device=device)

    q2 = (q_xyz ** 2).sum(dim=-1, keepdim=True)                   # [B,Q,1]
    k2 = (k_xyz ** 2).sum(dim=-1, keepdim=True).transpose(2, 1)   # [B,1,K]
    k_t = k_xyz.transpose(2, 1).contiguous()                      # [B,3,K]

    for s in range(0, Q, chunk):
        e = min(Q, s + chunk)
        q = q_xyz[:, s:e, :]                                      # [B,Qs,3]
        dot = torch.matmul(q, k_t)                                # [B,Qs,K]
        dist = q2[:, s:e, :] + k2 - 2.0 * dot                     # [B,Qs,K]
        dist = torch.clamp(dist, min=0.0)

        kk = min(k, K) if K > 0 else 1
        idx = torch.topk(dist, k=kk, dim=-1, largest=False).indices
        if idx.shape[-1] < k:
            pad = k - idx.shape[-1]
            idx = torch.cat([idx, idx[..., :1].repeat(1, 1, pad)], dim=-1)

        idx_out[:, s:e, :] = idx[:, :, :k]

    return idx_out


# ---- index_points  (pointnettransformer_classic_final_v5_patch_v2.py:773-789)
def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    points: [B,N,C]
    idx:    [B,S] or [B,S,K]
    return: [B,S,C] or [B,S,K,C]
    """
    B, N, C = points.shape
    idx = torch.clamp(idx, 0, N - 1)
    device = points.device

    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1

    batch_indices = torch.arange(B, device=device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx, :]


# ---- farthest_point_sample_stub  (pointnettransformer_classic_final_v5_patch_v2.py:792-806)
def farthest_point_sample_stub(xyz: torch.Tensor, M: int) -> torch.Tensor:
    """
    Mantiene la lógica del original:
    token subsample simple/rápido por batch.
    No reemplazamos el enfoque base del script.
    """
    B, N, _ = xyz.shape
    M = int(min(M, N))
    device = xyz.device

    idx = torch.empty((B, M), dtype=torch.long, device=device)
    for b in range(B):
        perm = torch.randperm(N, device=device)
        idx[b] = perm[:M]
    return idx


# ---- PointMLPEmbed  (pointnettransformer_classic_final_v5_patch_v2.py:812-829)
class PointMLPEmbed(nn.Module):
    """
    Embedding inicial por punto (MLP compartido).
    Entrada:  xyz [B,N,3]
    Salida:   feat [B,N,D]
    """
    def __init__(self, d_model: int = 256, hidden: int = 128, dropout: float = 0.0):
        super().__init__()
        self.d_model = int(d_model)
        self.net = nn.Sequential(
            nn.Linear(3, int(hidden)),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), int(d_model)),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        return self.net(xyz)


# ---- PositionalEncodingMLP  (pointnettransformer_classic_final_v5_patch_v2.py:832-847)
class PositionalEncodingMLP(nn.Module):
    """
    Positional encoding aprendido desde xyz.
    Suma pe = f(xyz) a los tokens.
    """
    def __init__(self, d_model: int = 256, hidden: int = 128, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, int(hidden)),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), int(d_model)),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        return self.net(xyz)


# ---- TransformerBlock  (pointnettransformer_classic_final_v5_patch_v2.py:850-875)
class TransformerBlock(nn.Module):
    """
    Wrapper simple sobre TransformerEncoderLayer con batch_first=True.
    """
    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        activation: str = "gelu",
        norm_first: bool = True,
    ):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation=str(activation),
            batch_first=True,
            norm_first=bool(norm_first),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


# ---- PointNetTransformerSegFast  (pointnettransformer_classic_final_v5_patch_v2.py:878-1001)
class PointNetTransformerSegFast(nn.Module):
    """
    Segmentación punto-a-punto FAST:
      xyz(N) -> tokens(M) -> transformer(M) -> head(M) -> logits_tokens
      logits_tokens -> propaga a N con kNN (N->M) => logits_full [B,N,C]

    Importante:
    - Este forward devuelve logits [B,N,C] SIEMPRE.
    """
    def __init__(
        self,
        num_classes: int,
        d_model: int = 256,
        embed_hidden: int = 128,
        depth: int = 4,
        nhead: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        use_pos_mlp: bool = True,
        pos_hidden: int = 128,
        norm_first: bool = True,
        activation: str = "gelu",
        head_hidden: int = 256,
        head_dropout: float = 0.1,
        token_subsample: int = 2048,
        prop_k: int = 3,
        prop_chunk: int = 2048,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.d_model = int(d_model)
        self.depth = int(depth)
        self.use_pos_mlp = bool(use_pos_mlp)

        self.token_subsample = int(token_subsample)
        self.prop_k = int(prop_k)
        self.prop_chunk = int(prop_chunk)

        self.embed = PointMLPEmbed(
            d_model=int(d_model),
            hidden=int(embed_hidden),
            dropout=float(dropout)
        )

        self.pos = (
            PositionalEncodingMLP(
                d_model=int(d_model),
                hidden=int(pos_hidden),
                dropout=float(dropout),
            )
            if self.use_pos_mlp
            else None
        )

        self.encoder = nn.ModuleList([
            TransformerBlock(
                d_model=int(d_model),
                nhead=int(nhead),
                dim_feedforward=int(dim_feedforward),
                dropout=float(dropout),
                activation=str(activation),
                norm_first=bool(norm_first),
            )
            for _ in range(int(depth))
        ])

        self.head = nn.Sequential(
            nn.Linear(int(d_model), int(head_hidden)),
            nn.ReLU(inplace=True),
            nn.Dropout(float(head_dropout)),
            nn.Linear(int(head_hidden), int(num_classes)),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        xyz: [B,N,3]
        return logits: [B,N,C]
        """
        B, N, _ = xyz.shape
        xyz = xyz.float()

        # --- token subsample ---
        M = int(min(self.token_subsample, N))
        if M < N:
            tok_idx = farthest_point_sample_stub(xyz, M)          # [B,M]
            tok_xyz = index_points(xyz, tok_idx)                  # [B,M,3]
        else:
            tok_xyz = xyz

        # --- embed tokens ---
        x = self.embed(tok_xyz)                                   # [B,M,D]
        if self.pos is not None:
            x = x + self.pos(tok_xyz)

        # --- transformer sobre tokens ---
        for blk in self.encoder:
            x = blk(x)                                            # [B,M,D]

        logits_tok = self.head(x)                                 # [B,M,C]

        # --- si M==N, listo ---
        if M == N:
            return logits_tok

        # --- propagación token -> full usando kNN chunked ---
        if xyz.device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", enabled=False):
                idx_nm = knn_indices_chunked(
                    q_xyz=_as_fp32(xyz),
                    k_xyz=_as_fp32(tok_xyz),
                    k=self.prop_k,
                    chunk=self.prop_chunk
                )
        else:
            idx_nm = knn_indices_chunked(
                q_xyz=_as_fp32(xyz),
                k_xyz=_as_fp32(tok_xyz),
                k=self.prop_k,
                chunk=self.prop_chunk
            )

        logits_nk = index_points(logits_tok, idx_nm)              # [B,N,k,C]
        logits_full = logits_nk.mean(dim=2)                       # [B,N,C]
        return logits_full
