#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dental_models.py -- registro de las 4 arquitecturas: argumentos propios (con los valores de la tesis como
defaults), cómo construirlas y qué optimizador usa cada una. `add_args` y `arch_of` NO importan torch.

Defaults de la tesis (de run_tanda_modelos_gpu1.sh y las corridas finales):
  pointnet   bs16 lr3e-4 Adam   dropout0.5  AMP  (corrida FPS 8192 aug: exp03_bs16_lr3e4_do05_bg003_amp)
  pointnetpp bs8  lr3e-4 Adam   dropout0.5  sin AMP  sa1(1024,0.10,32) sa2(256,0.20,32) sa3(64,0.40,32)
  dgcnn      bs8  lr2e-4 AdamW  dropout0.5  sin AMP  k20 emb_dims768 knn_chunk1024
  transformer bs4 lr2e-4 AdamW  AMP  dropout0.05 head_dropout0.05 d_model256 depth4 nhead8 ff512 pos_mlp norm_first gelu
  (todos: bg_weight 0.03, d21_internal 8, d11:1,d22:9, 120 épocas, wd 1e-4, grad_clip 1.0)
"""
from __future__ import annotations

import argparse
from typing import Any, Callable, Dict

MODELS = ("pointnet", "pointnetpp", "dgcnn", "pointnettransformer")


def _pointnet_args(p: argparse.ArgumentParser):
    p.set_defaults(batch_size=16, lr=3e-4, dropout=0.5, eval_batch_size=8)      # forward determinista: eval por lotes es seguro


def _pointnetpp_args(p: argparse.ArgumentParser):
    p.set_defaults(batch_size=8, lr=3e-4, dropout=0.5)
    p.add_argument("--sa1_npoint", type=int, default=1024)
    p.add_argument("--sa1_radius", type=float, default=0.10)
    p.add_argument("--sa1_nsample", type=int, default=32)
    p.add_argument("--sa2_npoint", type=int, default=256)
    p.add_argument("--sa2_radius", type=float, default=0.20)
    p.add_argument("--sa2_nsample", type=int, default=32)
    p.add_argument("--sa3_npoint", type=int, default=64)
    p.add_argument("--sa3_radius", type=float, default=0.40)
    p.add_argument("--sa3_nsample", type=int, default=32)


def _dgcnn_args(p: argparse.ArgumentParser):
    p.set_defaults(batch_size=8, lr=2e-4, dropout=0.5, eval_batch_size=8)       # forward determinista
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--emb_dims", type=int, default=768)           # el default antiguo era 1024; la tesis usó 768
    p.add_argument("--knn_chunk_size", type=int, default=1024)


def _transformer_args(p: argparse.ArgumentParser):
    p.set_defaults(batch_size=4, lr=2e-4, dropout=0.05)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--embed_hidden", type=int, default=128)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--dim_feedforward", type=int, default=512)
    p.add_argument("--head_hidden", type=int, default=256)
    p.add_argument("--head_dropout", type=float, default=0.05)
    p.add_argument("--pos_hidden", type=int, default=128)
    p.add_argument("--activation", type=str, default="gelu")
    p.add_argument("--token_subsample", type=int, default=2048)
    p.add_argument("--prop_k", type=int, default=3)
    p.add_argument("--prop_chunk", type=int, default=2048)
    # en los scripts antiguos estos dos eran store_true con default False (había que acordarse); ahora van activos
    p.add_argument("--no_pos_mlp", action="store_true", help="desactiva el MLP de posición (default: activo)")
    p.add_argument("--no_norm_first", action="store_true", help="desactiva pre-norm (default: activo)")
    p.add_argument("--use_pos_mlp", action="store_true", help="(legado, sin efecto: ya es el default)")
    p.add_argument("--norm_first", action="store_true", help="(legado, sin efecto: ya es el default)")


ADD_ARGS: Dict[str, Callable] = {
    "pointnet": _pointnet_args, "pointnetpp": _pointnetpp_args,
    "dgcnn": _dgcnn_args, "pointnettransformer": _transformer_args,
}
# Modelos que NO se deben entrenar con --use_amp. PointNet++ (smoke test del 27-nov en tu servidor): con AMP la pérdida de
# entrenamiento sale NaN desde el primer batch (probable causa: three_nn/three_interpolate calculan 1/dist con dist en fp16,
# donde clamp(min=1e-10) queda en 0 para los puntos que coinciden con un centroide). La corrida de la tesis tampoco usó AMP.
AMP_UNSAFE = ("pointnetpp",)
# AMP por defecto = lo que usaron las corridas FPS 8192 de la tesis (run_meta.json): PointNet y Transformer con AMP; PointNet++ y DGCNN sin AMP.
# --use_amp fuerza AMP (PointNet++ lo ignora, ver AMP_UNSAFE); --no_amp lo apaga.
AMP_DEFAULT = {"pointnet": True, "pointnetpp": False, "dgcnn": False, "pointnettransformer": True}
OPTIMIZER = {"pointnet": "adam", "pointnetpp": "adam", "dgcnn": "adamw", "pointnettransformer": "adamw"}
ARCH_KEYS = {
    "pointnet": ["dropout"],
    "pointnetpp": ["dropout", "sa1_npoint", "sa1_radius", "sa1_nsample", "sa2_npoint", "sa2_radius", "sa2_nsample",
                   "sa3_npoint", "sa3_radius", "sa3_nsample"],
    "dgcnn": ["dropout", "k", "emb_dims", "knn_chunk_size"],
    "pointnettransformer": ["dropout", "d_model", "embed_hidden", "depth", "nhead", "dim_feedforward", "head_hidden",
                            "head_dropout", "pos_hidden", "activation", "token_subsample", "prop_k", "prop_chunk",
                            "use_pos_mlp", "norm_first"],
}


def finalize_args(model: str, a: argparse.Namespace) -> argparse.Namespace:
    """Resuelve flags derivados (Transformer: pos_mlp / norm_first activos salvo --no_*; AMP según AMP_DEFAULT)."""
    a.use_amp = False if getattr(a, "no_amp", False) else (True if getattr(a, "use_amp", False) else AMP_DEFAULT[model])
    if model == "pointnettransformer":
        a.use_pos_mlp = not bool(a.no_pos_mlp)
        a.norm_first = not bool(a.no_norm_first)
    return a


def arch_of(model: str, a: argparse.Namespace) -> Dict[str, Any]:
    return {k: getattr(a, k) for k in ARCH_KEYS[model]}


def build_model(model: str, a: argparse.Namespace, C: int):
    """Construye la arquitectura (requiere torch)."""
    C = int(C)
    if model == "pointnet":
        from model_pointnet import PointNetSeg
        return PointNetSeg(num_classes=C, dropout=float(a.dropout))
    if model == "pointnetpp":
        from model_pointnetpp import PointNetPP_Seg
        return PointNetPP_Seg(
            num_classes=C, sa1_npoint=int(a.sa1_npoint), sa1_radius=float(a.sa1_radius), sa1_nsample=int(a.sa1_nsample),
            sa2_npoint=int(a.sa2_npoint), sa2_radius=float(a.sa2_radius), sa2_nsample=int(a.sa2_nsample),
            sa3_npoint=int(a.sa3_npoint), sa3_radius=float(a.sa3_radius), sa3_nsample=int(a.sa3_nsample),
            dropout=float(a.dropout), use_bn=True)
    if model == "dgcnn":
        from model_dgcnn import DGCNN_Seg
        return DGCNN_Seg(num_classes=C, k=int(a.k), emb_dims=int(a.emb_dims), dropout=float(a.dropout),
                         knn_chunk_size=int(a.knn_chunk_size))
    if model == "pointnettransformer":
        from model_pointnettransformer import PointNetTransformerSegFast
        return PointNetTransformerSegFast(
            num_classes=C, d_model=int(a.d_model), embed_hidden=int(a.embed_hidden), depth=int(a.depth),
            nhead=int(a.nhead), dim_feedforward=int(a.dim_feedforward), dropout=float(a.dropout),
            use_pos_mlp=bool(a.use_pos_mlp), pos_hidden=int(a.pos_hidden), norm_first=bool(a.norm_first),
            activation=str(a.activation), head_hidden=int(a.head_hidden), head_dropout=float(a.head_dropout),
            token_subsample=int(a.token_subsample), prop_k=int(a.prop_k), prop_chunk=int(a.prop_chunk))
    raise ValueError(model)
