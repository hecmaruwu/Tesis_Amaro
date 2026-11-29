#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dental_metrics.py  (numpy puro, sin torch)

Métricas POR MUESTRA, independientes del tamaño de batch, para entrenamiento, validación y test.
Son las mismas definiciones que usan los scripts de la tesis en `test_metrics_filtered.json`
(`_compute_metrics_from_logits` con batch 1), pero calculadas para todo un batch de una vez
a partir de matrices de confusión [B, C, C] (filas = GT, columnas = predicción).

Definiciones (idénticas a los scripts finales):
  - «tesis» (mask_gt_bg=True): se descartan los puntos con gt == bg antes de contar TP/FP/FN
    (un falso positivo sobre fondo real NO penaliza).
  - «conBg» / `*_withbg` (mask_gt_bg=False): todos los puntos cuentan; el fondo real puede ser FP.
  - F1/IoU macro: promedio sobre clases != bg, omitiendo las que tienen tp+fp+fn == 0.
  - Una muestra es «válida» si tiene al menos un punto con gt != bg (las only-bg se ignoran igual
    que en run_epoch_filtered_only_bg).
  - Todas las métricas de una época son el promedio sobre muestras válidas; la pérdida es la
    pérdida ponderada exacta de la época (suma ponderada / suma de pesos), no un promedio de lotes.
Además: métricas «estándar» (OA, mAcc, mIoU) sobre la matriz acumulada y por clase.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-8
BASE_KEYS = ("acc_all", "acc_no_bg", "f1_macro", "iou_macro", "d21_acc", "d21_f1", "d21_iou",
             "d21_bin_acc_all", "pred_bg_frac")
EXTRA_KEYS = ("f1_macro_withbg", "d21_f1_withbg")


def parse_teeth(spec: Optional[str]) -> List[Tuple[str, int]]:
    """'d11:1,d22:9' -> [('d11',1),('d22',9)] (se conserva el último de cada nombre)."""
    seen: Dict[str, int] = {}
    order: List[str] = []
    for tok in (spec or "").split(","):
        tok = tok.strip()
        if ":" not in tok:
            continue
        name, idx = tok.split(":", 1)
        name = name.strip()
        try:
            v = int(idx)
        except ValueError:
            continue
        if not name:
            continue
        if name not in seen:
            order.append(name)
        seen[name] = v
    return [(n, seen[n]) for n in order]


# --------------------------------------------------------------------------- confusión
def confusion_batch(pred: np.ndarray, gt: np.ndarray, C: int) -> np.ndarray:
    """pred, gt: [B,N] (o [N]) -> conf [B,C,C]; filas = GT, columnas = pred."""
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    if gt.ndim == 1:
        pred, gt = pred[None], gt[None]
    if pred.shape != gt.shape:
        raise ValueError(f"pred {pred.shape} y gt {gt.shape} deben tener la misma forma")
    if gt.size and (gt.min() < 0 or gt.max() >= C or pred.min() < 0 or pred.max() >= C):
        raise ValueError(f"etiquetas fuera de [0,{C-1}]: gt=[{gt.min()},{gt.max()}] pred=[{pred.min()},{pred.max()}]")
    B = gt.shape[0]
    off = (np.arange(B, dtype=np.int64) * (C * C))[:, None]
    idx = off + gt.astype(np.int64) * C + pred.astype(np.int64)
    return np.bincount(idx.ravel(), minlength=B * C * C).reshape(B, C, C)


def _mask_gt_bg(conf: np.ndarray, bg: int) -> np.ndarray:
    cf = conf.copy()
    cf[:, bg, :] = 0
    return cf


def macro_scores_batch(conf: np.ndarray, bg: int, mask_gt_bg: bool) -> Tuple[np.ndarray, np.ndarray]:
    cf = _mask_gt_bg(conf, bg) if mask_gt_bg else conf
    cf = cf.astype(np.float64)
    tp = np.einsum("bcc->bc", cf)
    row = cf.sum(axis=2)
    col = cf.sum(axis=1)
    fp = col - tp
    fn = row - tp
    denom = tp + fp + fn
    valid = denom > 0
    valid[:, bg] = False
    f1 = 2.0 * tp / (2.0 * tp + fp + fn + EPS)
    iou = tp / (denom + EPS)
    n = valid.sum(axis=1)
    safe = np.maximum(n, 1)
    f1m = np.where(n > 0, (f1 * valid).sum(axis=1) / safe, 0.0)
    ioum = np.where(n > 0, (iou * valid).sum(axis=1) / safe, 0.0)
    return f1m, ioum


def binary_scores_batch(conf: np.ndarray, cls: int, bg: int, mask_gt_bg: bool):
    """Una clase contra el resto -> (acc, f1, iou), cada uno [B]."""
    cf = _mask_gt_bg(conf, bg) if mask_gt_bg else conf
    cf = cf.astype(np.float64)
    total = cf.sum(axis=(1, 2))
    tp = cf[:, cls, cls]
    fp = cf[:, :, cls].sum(axis=1) - tp
    fn = cf[:, cls, :].sum(axis=1) - tp
    tn = total - tp - fp - fn
    acc = (tp + tn) / (tp + tn + fp + fn + EPS)
    f1 = 2.0 * tp / (2.0 * tp + fp + fn + EPS)
    iou = tp / (tp + fp + fn + EPS)
    z = total == 0
    return np.where(z, 0.0, acc), np.where(z, 0.0, f1), np.where(z, 0.0, iou)


def sample_metrics_batch(pred: np.ndarray, gt: np.ndarray, C: int, bg: int, d21: int,
                         teeth: Sequence[Tuple[str, int]] = ()) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Devuelve (dict de arrays [B], conf [B,C,C]). Incluye la clave 'valid' (bool)."""
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    if gt.ndim == 1:
        pred, gt = pred[None], gt[None]
    conf = confusion_batch(pred, gt, C)
    Npts = float(gt.shape[1])

    out: Dict[str, np.ndarray] = {}
    cf64 = conf.astype(np.float64)
    out["acc_all"] = np.einsum("bcc->b", cf64) / max(Npts, 1.0)
    cfm = _mask_gt_bg(conf, bg).astype(np.float64)
    n_fg = cfm.sum(axis=(1, 2))
    out["acc_no_bg"] = np.where(n_fg > 0, np.einsum("bcc->b", cfm) / np.maximum(n_fg, 1.0), 0.0)
    out["f1_macro"], out["iou_macro"] = macro_scores_batch(conf, bg, True)
    out["d21_acc"], out["d21_f1"], out["d21_iou"] = binary_scores_batch(conf, d21, bg, True)
    out["d21_bin_acc_all"], _, _ = binary_scores_batch(conf, d21, bg, False)
    out["pred_bg_frac"] = cf64[:, :, bg].sum(axis=1) / max(Npts, 1.0)
    out["f1_macro_withbg"], _ = macro_scores_batch(conf, bg, False)
    _, out["d21_f1_withbg"], _ = binary_scores_batch(conf, d21, bg, False)
    for name, idx in teeth:
        a, f, i = binary_scores_batch(conf, idx, bg, True)
        ab, fb, ib = binary_scores_batch(conf, idx, bg, False)
        out[f"{name}_acc"], out[f"{name}_f1"], out[f"{name}_iou"] = a, f, i
        out[f"{name}_bin_acc_all"] = ab
        out[f"{name}_f1_withbg"] = fb
        out[f"{name}_iou_withbg"] = ib
    out["gt_bg_frac"] = cf64[:, bg, :].sum(axis=1) / max(Npts, 1.0)
    out["n_d21_gt"] = cf64[:, d21, :].sum(axis=1)
    out["valid"] = n_fg > 0
    return out, conf


# --------------------------------------------------------------------------- acumulador
class EpochAccumulator:
    """Acumula muestras (batch a batch) y entrega métricas por muestra y matriz de confusión."""

    def __init__(self, C: int, bg: int = 0, d21: int = 8, teeth: Sequence[Tuple[str, int]] = ()):
        self.C, self.bg, self.d21 = int(C), int(bg), int(d21)
        self.teeth = list(teeth)
        self._chunks: List[Dict[str, np.ndarray]] = []
        self._confs: List[np.ndarray] = []
        self._rows: List[np.ndarray] = []
        self.loss_sum = 0.0
        self.w_sum = 0.0
        self._n = 0

    def add(self, pred: np.ndarray, gt: np.ndarray, loss_sum: float = 0.0, w_sum: float = 0.0,
            row_ids: Optional[Sequence[int]] = None) -> None:
        m, conf = sample_metrics_batch(pred, gt, self.C, self.bg, self.d21, self.teeth)
        B = conf.shape[0]
        self._chunks.append(m)
        self._confs.append(conf)
        rid = np.arange(self._n, self._n + B) if row_ids is None else np.asarray(row_ids, dtype=np.int64)
        if rid.shape[0] != B:
            raise ValueError("row_ids debe tener B elementos")
        self._rows.append(rid)
        self._n += B
        self.loss_sum += float(loss_sum)
        self.w_sum += float(w_sum)

    # ---- tablas
    def per_sample(self) -> Dict[str, np.ndarray]:
        if not self._chunks:
            return {}
        keys = self._chunks[0].keys()
        out = {k: np.concatenate([c[k] for c in self._chunks]) for k in keys}
        out["row_i"] = np.concatenate(self._rows)
        return out

    def conf_total(self, only_valid: bool = True) -> np.ndarray:
        if not self._confs:
            return np.zeros((self.C, self.C), dtype=np.int64)
        conf = np.concatenate(self._confs, axis=0)
        if only_valid:
            conf = conf[self.per_sample()["valid"]]
        return conf.sum(axis=0)

    # ---- resumen
    def summary(self, filtered: bool = True) -> Dict[str, float]:
        ps = self.per_sample()
        out: Dict[str, float] = {}
        out["loss"] = float(self.loss_sum / self.w_sum) if self.w_sum > 0 else 0.0
        if not ps:
            return out
        sel = ps["valid"] if filtered else np.ones_like(ps["valid"], dtype=bool)
        keys = list(BASE_KEYS) + list(EXTRA_KEYS)
        for name, _ in self.teeth:
            keys += [f"{name}_acc", f"{name}_f1", f"{name}_iou", f"{name}_bin_acc_all",
                     f"{name}_f1_withbg", f"{name}_iou_withbg"]
        for k in keys:
            out[k] = float(ps[k][sel].mean()) if sel.any() else 0.0
        out["n_samples"] = int(ps["valid"].shape[0])
        out["n_valid_samples"] = int(ps["valid"].sum())
        out["ignored_rows"] = [int(r) for r in ps["row_i"][~ps["valid"]]]
        return out

    def report(self, bootstrap: int = 2000, seed: int = 0) -> Dict:
        """test_report.json: tesis, sin filtrar, estricta (conBg), estándar, por clase e IC95 bootstrap."""
        ps = self.per_sample()
        thesis = self.summary(filtered=True)
        conf = self.conf_total(only_valid=True)
        rep = {
            "thesis": thesis,
            "unfiltered": self.summary(filtered=False),
            "con_bg": {k: thesis.get(k) for k in thesis if k.endswith("_withbg")},
            "standard": standard_from_conf(conf, self.bg),
            "per_class": per_class_from_conf(conf, self.bg),
        }
        ci = {}
        if ps and ps["valid"].sum() > 1 and bootstrap > 0:
            for k in ("f1_macro", "iou_macro", "d21_f1", "d21_iou", "f1_macro_withbg", "d21_f1_withbg"):
                ci[k] = list(bootstrap_ci(ps[k][ps["valid"]], bootstrap, seed))
        rep["ci95_bootstrap"] = ci
        return rep


def bootstrap_ci(v: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# --------------------------------------------------------------------------- estándar / por clase
def standard_from_conf(conf: np.ndarray, bg: int) -> Dict[str, float]:
    """OA, mIoU con fondo (estilo S3DIS), mIoU de dientes con y sin FP de fondo, mAcc, IoU del fondo."""
    C = conf.shape[0]
    total = conf.sum()
    out = {"oa_all": float(np.trace(conf) / (total + EPS))}

    def mean_iou(cf, classes):
        vals = []
        for c in classes:
            tp = cf[c, c]
            fp = cf[:, c].sum() - tp
            fn = cf[c, :].sum() - tp
            if tp + fp + fn == 0:
                continue
            vals.append(tp / (tp + fp + fn + EPS))
        return float(np.mean(vals)) if vals else 0.0

    teeth = [c for c in range(C) if c != bg]
    out["miou_all_classes"] = mean_iou(conf, range(C))
    out["miou_teeth_withbg"] = mean_iou(conf, teeth)
    cf = conf.copy()
    cf[bg, :] = 0
    out["miou_teeth_nobgFP"] = mean_iou(cf, teeth)
    rec = [conf[c, c] / (conf[c, :].sum() + EPS) for c in range(C) if conf[c, :].sum() > 0]
    out["mean_class_acc_all"] = float(np.mean(rec)) if rec else 0.0
    tp = conf[bg, bg]
    out["iou_bg"] = float(tp / (conf[bg, :].sum() + conf[:, bg].sum() - tp + EPS))
    return out


def per_class_from_conf(conf: np.ndarray, bg: int) -> List[Dict[str, float]]:
    C = conf.shape[0]
    out = []
    for c in range(C):
        tp = conf[c, c]
        fn = conf[c, :].sum() - tp
        fp_all = conf[:, c].sum() - tp
        fp_fg = conf[[g for g in range(C) if g not in (c, bg)], c].sum() if C > 2 else 0
        sup = conf[c, :].sum()
        out.append({
            "class_idx": c,
            "support_points": int(sup),
            "recall": float(tp / (tp + fn + EPS)),
            "precision_nobgFP": float(tp / (tp + fp_fg + EPS)),
            "precision_withbgFP": float(tp / (tp + fp_all + EPS)),
            "f1_nobgFP": float(2 * tp / (2 * tp + fp_fg + fn + EPS)),
            "f1_withbgFP": float(2 * tp / (2 * tp + fp_all + fn + EPS)),
            "iou_nobgFP": float(tp / (tp + fp_fg + fn + EPS)),
            "iou_withbgFP": float(tp / (tp + fp_all + fn + EPS)),
        })
    return out
