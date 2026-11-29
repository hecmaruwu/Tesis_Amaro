#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dental_plots.py  (matplotlib + numpy, sin torch)

- plot_pointcloud_all_classes / plot_errors / plot_d21_focus: copiados de los scripts patch_v2
  (misma apariencia). Única diferencia: _to_np ya no necesita torch (acepta ndarray o cualquier
  objeto con .detach().cpu().numpy()).
- plot_curves: curva train / val / (train_eval opcional) con estilo fijo, eje Y en [0,1] para las
  métricas acotadas, línea de mejor época y rejilla. Es la misma función para los 4 modelos, así
  las figuras quedan comparables entre arquitecturas.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _to_np(a) -> np.ndarray:
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    a = np.asarray(a)
    if not a.flags["C_CONTIGUOUS"]:
        a = np.ascontiguousarray(a)
    return a


def _class_colors(C: int):
    cmap = plt.colormaps.get_cmap("tab20")
    C = max(int(C), 2)
    return [cmap(i / max(C - 1, 1)) for i in range(C)]


def _safe_savefig(path: Path, warn=None):
    try:
        plt.savefig(path, bbox_inches="tight")
    except Exception as e:  # noqa: BLE001
        if warn is not None:
            warn(f"[WARN] matplotlib savefig falló en {path}: {e!r}")
    finally:
        try:
            plt.close()
        except Exception:  # noqa: BLE001
            pass


def plot_pointcloud_all_classes(xyz, y_gt, y_pr, out_png: Path, C: int, title: str = "",
                                s: float = 1.0, warn=None):
    out_png = Path(out_png); out_png.parent.mkdir(parents=True, exist_ok=True)
    xyz = _to_np(xyz).astype(np.float32, copy=False)
    y_gt = _to_np(y_gt).astype(np.int32, copy=False).reshape(-1)
    y_pr = _to_np(y_pr).astype(np.int32, copy=False).reshape(-1)
    cols = _class_colors(C)
    c_gt = np.array([cols[int(k)] for k in y_gt], dtype=np.float32)
    c_pr = np.array([cols[int(k)] for k in y_pr], dtype=np.float32)
    fig = plt.figure(figsize=(12, 5), dpi=200)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax1.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=c_gt, s=s, linewidths=0, depthshade=False)
    ax2.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=c_pr, s=s, linewidths=0, depthshade=False)
    ax1.set_title("GT (todas las clases)", fontsize=10)
    ax2.set_title("Pred (todas las clases)", fontsize=10)
    for ax in (ax1, ax2):
        ax.set_axis_off(); ax.view_init(elev=20, azim=45)
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    _safe_savefig(out_png, warn)


def plot_errors(xyz, y_gt, y_pr, out_png: Path, bg: int = 0, title: str = "", s: float = 1.0, warn=None):
    out_png = Path(out_png); out_png.parent.mkdir(parents=True, exist_ok=True)
    xyz = _to_np(xyz).astype(np.float32, copy=False)
    y_gt = _to_np(y_gt).astype(np.int32, copy=False).reshape(-1)
    y_pr = _to_np(y_pr).astype(np.int32, copy=False).reshape(-1)
    ok = (y_gt == y_pr)
    c = np.zeros((xyz.shape[0], 4), dtype=np.float32)
    c[:, :] = (0.75, 0.75, 0.75, 1.0)
    c[~ok, :] = (0.85, 0.10, 0.10, 1.0)
    c[y_gt == int(bg), :] = (0.85, 0.85, 0.85, 0.6)
    fig = plt.figure(figsize=(6, 5), dpi=200)
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=c, s=s, linewidths=0, depthshade=False)
    ax.set_axis_off(); ax.view_init(elev=20, azim=45)
    ax.set_title("Errores (rojo) | Correcto (gris)", fontsize=10)
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    _safe_savefig(out_png, warn)


def plot_d21_focus(xyz, y_gt, y_pr, out_png: Path, d21_idx: int, bg: int = 0, title: str = "",
                   s: float = 1.2, warn=None):
    out_png = Path(out_png); out_png.parent.mkdir(parents=True, exist_ok=True)
    xyz = _to_np(xyz).astype(np.float32, copy=False)
    y_gt = _to_np(y_gt).astype(np.int32, copy=False).reshape(-1)
    y_pr = _to_np(y_pr).astype(np.int32, copy=False).reshape(-1)
    gt21 = (y_gt == int(d21_idx)); pr21 = (y_pr == int(d21_idx))
    tp = gt21 & pr21
    err = ((~gt21) & pr21) | (gt21 & (~pr21))
    c = np.zeros((xyz.shape[0], 4), dtype=np.float32)
    c[:, :] = (0.75, 0.75, 0.75, 1.0)
    c[y_gt == int(bg), :] = (0.85, 0.85, 0.85, 0.6)
    c[tp, :] = (0.10, 0.75, 0.25, 1.0)
    c[err, :] = (0.85, 0.10, 0.10, 1.0)
    fig = plt.figure(figsize=(6, 5), dpi=200)
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=c, s=s, linewidths=0, depthshade=False)
    ax.set_axis_off(); ax.view_init(elev=20, azim=45)
    ax.set_title("Foco d21: TP (verde) | FP/FN (rojo)", fontsize=10)
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    _safe_savefig(out_png, warn)


# ----------------------------------------------------------------------------------------------
# Curvas comparables
# ----------------------------------------------------------------------------------------------
_BOUNDED_SUFFIXES = ("acc", "f1", "iou", "acc_all", "acc_no_bg", "bin_acc_all", "bg_frac",
                     "f1_withbg", "iou_withbg", "f1_macro", "iou_macro")


def _is_bounded(metric: str) -> bool:
    """True para métricas en [0,1] (todo menos loss/lr/sec)."""
    m = metric.lower()
    if m in ("loss", "lr", "sec") or m.endswith("_loss"):
        return False
    return m.endswith(_BOUNDED_SUFFIXES)


def plot_curves(metric: str, y_train: Sequence[float], y_val: Sequence[float], out_png: Path,
                best_epoch: Optional[int] = None, y_train_eval: Optional[Sequence[float]] = None,
                title: Optional[str] = None, ylim: Optional[Sequence[float]] = None):
    """
    Curva de `metric` por época (eje X = 1..E).
      train       : promedio durante la época con el modelo en train (con aumentación/dropout).
      train_eval  : (opcional) subconjunto de train evaluado en modo eval, mismas condiciones que val.
      val         : validación (modo eval).
    Las métricas acotadas (acc/f1/iou/...) usan siempre ylim [0,1] para poder superponer modelos.
    """
    out_png = Path(out_png); out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    x_tr = np.arange(1, len(y_train) + 1)
    x_va = np.arange(1, len(y_val) + 1)
    ax.plot(x_tr, list(y_train), label="train", color="#1f77b4", lw=1.6)
    if y_train_eval is not None and len(y_train_eval) > 0:
        xe = np.arange(1, len(y_train_eval) + 1)
        ax.plot(xe, list(y_train_eval), label="train (eval)", color="#2ca02c", lw=1.3, ls="--")
    ax.plot(x_va, list(y_val), label="val", color="#d62728", lw=1.6)
    if best_epoch is not None and int(best_epoch) > 0:
        ax.axvline(int(best_epoch), ls=":", color="k", lw=1.0, label=f"mejor época={int(best_epoch)}")
    ax.set_xlabel("época"); ax.set_ylabel(metric)
    ax.set_title(title or f"{metric} (train vs val)")
    if ylim is not None:
        ax.set_ylim(*ylim)
    elif _is_bounded(metric):
        ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=250)
    plt.close(fig)


def plot_models_overlay(metric: str, curves: Dict[str, Sequence[float]], out_png: Path,
                        title: Optional[str] = None, ylim: Optional[Sequence[float]] = None,
                        best: Optional[Dict[str, int]] = None):
    """Superpone la curva de validación de varios modelos/corridas en un mismo gráfico."""
    out_png = Path(out_png); out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cmap = plt.colormaps.get_cmap("tab10")
    for i, (name, ys) in enumerate(curves.items()):
        ax.plot(np.arange(1, len(ys) + 1), list(ys), label=name, color=cmap(i % 10), lw=1.5)
        if best and name in best and best[name] and 1 <= best[name] <= len(ys):
            ax.plot([best[name]], [ys[best[name] - 1]], marker="o", color=cmap(i % 10), ms=5)
    ax.set_xlabel("época"); ax.set_ylabel(metric)
    ax.set_title(title or f"{metric}: comparación (val)")
    if ylim is not None:
        ax.set_ylim(*ylim)
    elif _is_bounded(metric):
        ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="best")
    fig.tight_layout(); fig.savefig(out_png, dpi=250); plt.close(fig)
