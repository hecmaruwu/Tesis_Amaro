#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dental_torch.py -- ÚNICO módulo con tensores. Implementa la interfaz `engine` de dental_engine.py.

Se mantiene deliberadamente corto y usa las mismas llamadas torch que los scripts patch_v2:
  - pérdida: CrossEntropy con peso por clase (bg_weight en el fondo). Aquí se calcula con reduction='sum' y se
    divide por la suma de pesos => es EXACTAMENTE nn.CrossEntropyLoss(weight=w) (media ponderada) para el backward,
    pero además devolvemos (loss_sum, w_sum) para que la pérdida de la época sea exacta.
  - AMP, grad-clip (unscale_ antes de clip), cosine annealing T_max=epochs eta_min=1e-6: igual que antes.
  - Evaluación determinista: cada llamada a eval_batch fija la semilla con torch.random.fork_rng
    (PointNet++ y el Transformer usan randint/randperm en el forward, también en eval).
"""
from __future__ import annotations

import contextlib
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name == "cuda" and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    return torch.device("cpu")


def torch_load(path, map_location="cpu"):
    """torch.load tolerante: torch>=2.6 usa weights_only=True por defecto y rechaza objetos que no sean tensores/primitivos
    (p.ej. escalares numpy dentro de 'extra' o un Namespace guardado por scripts antiguos). Son tus propios checkpoints."""
    try:
        return torch.load(Path(path), map_location=map_location, weights_only=False)
    except TypeError:                       # torch < 1.13: no existe weights_only
        return torch.load(Path(path), map_location=map_location)


def _amp_enabled(device: torch.device, use_amp: bool) -> bool:
    return bool(use_amp) and device.type == "cuda" and torch.cuda.is_available()


def _make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except Exception:  # noqa: BLE001
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast(enabled: bool):
    if not enabled:
        return contextlib.nullcontext()
    try:
        return torch.amp.autocast("cuda", enabled=True)
    except Exception:  # noqa: BLE001
        return torch.cuda.amp.autocast(enabled=True)


class TorchEngine:
    def __init__(self, model: nn.Module, device: torch.device, C: int, bg: int, bg_weight: float, optimizer: str,
                 lr: float, weight_decay: float, epochs: int, grad_clip: Optional[float] = 1.0, use_amp: bool = False):
        self.model = model.to(device)
        self.device = device
        self.C = int(C)
        w = torch.ones(self.C, device=device, dtype=torch.float32)
        w[int(bg)] = float(bg_weight)
        self.w = w
        name = optimizer.lower()
        if name == "adamw":
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        elif name == "adam":
            self.opt = torch.optim.Adam(self.model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        else:
            raise ValueError(f"optimizador desconocido: {optimizer}")
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=int(epochs), eta_min=1e-6)
        self.grad_clip = grad_clip
        self.amp = _amp_enabled(device, use_amp)
        self.scaler = _make_grad_scaler(self.amp)

    # ---- modos
    def set_train(self) -> None:
        self.model.train()

    def set_eval(self) -> None:
        self.model.eval()

    # ---- pérdida ponderada exacta
    def _loss(self, logits: torch.Tensor, y: torch.Tensor):
        flat = logits.reshape(-1, self.C).float()
        tgt = y.reshape(-1)
        loss_sum = F.cross_entropy(flat, tgt, weight=self.w, reduction="sum")
        w_sum = self.w[tgt].sum()
        return loss_sum, w_sum

    # ---- un paso de entrenamiento
    def train_batch(self, xyz: np.ndarray, y: np.ndarray):
        x = torch.from_numpy(xyz).to(self.device, non_blocking=True)
        t = torch.from_numpy(y).to(self.device, non_blocking=True)
        self.opt.zero_grad(set_to_none=True)
        with _autocast(self.amp):
            logits = self.model(x)
            loss_sum, w_sum = self._loss(logits, t)
            loss = loss_sum / w_sum
        if self.amp:
            self.scaler.scale(loss).backward()
            if self.grad_clip is not None and self.grad_clip > 0:
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.grad_clip))
            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            loss.backward()
            if self.grad_clip is not None and self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.grad_clip))
            self.opt.step()
        pred = logits.detach().argmax(dim=-1).cpu().numpy().astype(np.int64)
        return pred, float(loss_sum.detach().item()), float(w_sum.detach().item())

    # ---- evaluación determinista (sin AMP, sin grad)
    @torch.no_grad()
    def eval_batch(self, xyz: np.ndarray, y: np.ndarray, seed: int):
        devs = []
        if self.device.type == "cuda":
            devs = [self.device.index if self.device.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=devs):
            torch.manual_seed(int(seed))
            x = torch.from_numpy(xyz).to(self.device, non_blocking=True)
            t = torch.from_numpy(y).to(self.device, non_blocking=True)
            logits = self.model(x)
            loss_sum, w_sum = self._loss(logits, t)
        pred = logits.argmax(dim=-1).cpu().numpy().astype(np.int64)
        return pred, float(loss_sum.item()), float(w_sum.item())

    # ---- scheduler / lr
    def step_scheduler(self) -> None:
        self.sched.step()

    def current_lr(self) -> float:
        return float(self.opt.param_groups[0]["lr"])

    # ---- checkpoints  (clave "model" compatible con los best.pt de los scripts patch_v2)
    def save(self, path, extra: Dict[str, Any]) -> None:
        path = Path(path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save({"model": self.model.state_dict(), "opt": self.opt.state_dict(), "sched": self.sched.state_dict(),
                    "scaler": self.scaler.state_dict() if self.amp else None, "extra": dict(extra)}, tmp)
        tmp.replace(path)

    def load(self, path) -> Dict[str, Any]:
        ck = torch_load(path, map_location=self.device)
        self.model.load_state_dict(ck["model"])
        if "opt" in ck and ck["opt"] is not None:
            try:
                self.opt.load_state_dict(ck["opt"])
                self.sched.load_state_dict(ck["sched"])
                if self.amp and ck.get("scaler") is not None:
                    self.scaler.load_state_dict(ck["scaler"])
            except Exception:  # noqa: BLE001  (best.pt legado solo trae el modelo)
                pass
        return dict(ck.get("extra", {}))
