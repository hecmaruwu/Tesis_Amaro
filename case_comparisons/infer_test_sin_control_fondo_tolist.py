#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
infer_test_sin_control_fondo.py

Inferencia SOLO (sin entrenar) de un checkpoint de la tesis sobre un TEST
construido SIN control de fondo (cap_bg), y comparación con el test original
(con cap_bg=0.8) bajo exactamente las mismas métricas del entrenamiento.

QUÉ HACE
--------
1) Carga el modelo con las MISMAS clases de los scripts de entrenamiento finales
   (se importan desde --scripts_dir; no se reescribe ninguna arquitectura):
     pointnet      -> pointnet_classic_final_v8_patch.py          : PointNetSeg
     pointnetpp    -> pointnetpp_classic_final_v1_patch.py        : PointNetPP_Seg
     dgcnn         -> train_dgcnn_classic_only_fixed_v9_patch.py  : DGCNN_Seg
     pntransformer -> pointnettransformer_classic_final_v5_patch.py : PointNetTransformerSegFast
   Los hiperparámetros se leen de run_meta.json (junto al checkpoint) y se
   pueden sobreescribir con --model_kwargs '{"k":20,"emb_dims":768}'.

2) Arma los tests a evaluar (todos con N=8192 y normalización a esfera unitaria
   por muestra, igual que NPZDataset del entrenamiento):
     - ref_capped      : X_test.npz/Y_test.npz EXISTENTE del dataset de la tesis
                         (--capped_dir). Sirve para verificar que el script
                         reproduce test_metrics_filtered.json.
     - merged_nocap    : test del dataset merged de 200k puntos (--merged_dir),
                         submuestreado UNIFORME a N, sin cap_bg.
     - merged_cap<x>   : (opcional, --cap_bg 0.8) mismo test merged y mismas
                         semillas, pero CON cap_bg, para comparar pareado.

3) Métricas (idénticas a _compute_metrics_from_logits de los scripts finales,
   promedio por muestra sobre muestras válidas; las only-background se ignoran
   igual que run_epoch_filtered_only_bg):
     acc_all, acc_no_bg, f1_macro, iou_macro, d21_acc, d21_f1, d21_iou,
     d21_bin_acc_all, pred_bg_frac
   Más métricas EXTRA (no están en la tesis) que SÍ incluyen los puntos de fondo
   como posibles falsos positivos:  f1_macro_withbg, d21_f1_withbg.

USO (ejemplos)
--------------
python scripts_last_version/infer_test_sin_control_fondo.py \
  --model dgcnn \
  --ckpt outputs/dgcnn/grid_pro_runner_v2_gpu1/exp06_bs8_lr2e4_k20_emb768_bg003/best.pt \
  --merged_dir data/Teeth_3ds/merged_200000_safe_excl_wisdom_upper_only \
  --capped_dir data/Teeth_3ds/fixed_split/8192/upper_only_surf_global_excl_wisdom_seed42_aug2 \
  --cap_bg 0.8 --seeds 42 43 44 45 46 \
  --out_dir outputs/inference_sin_cap/dgcnn

Prueba rápida del pipeline numérico sin modelo ni datos:
python scripts_last_version/infer_test_sin_control_fondo.py --selftest

NOTAS
-----
- Solo muestreo ALEATORIO (el pipeline final de la tesis usa random; FPS no está
  implementado aquí).
- La partición test sale de X_test.npz del merged (random_split seed=42 de
  build_merged_pointcloud_dataset_surf_global.py). NO se replica
  --ensure_coverage (que podría haber agregado muestras de train al test).
- Los modelos se entrenaron con cap_bg=0.8; evaluar sin cap es un cambio de
  distribución entre entrenamiento y test, no solo un cambio de métrica.
"""

import os
import sys
import csv
import json
import time
import argparse
import importlib.util
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable

import numpy as np

# ------------------------------------------------------------
# Modelos finales de la tesis (script, clase)
# ------------------------------------------------------------
MODEL_SPECS = {
    "pointnet": ("pointnet_classic_final_v8_patch.py", "PointNetSeg"),
    "pointnetpp": ("pointnetpp_classic_final_v1_patch.py", "PointNetPP_Seg"),
    "dgcnn": ("train_dgcnn_classic_only_fixed_v9_patch.py", "DGCNN_Seg"),
    "pntransformer": ("pointnettransformer_classic_final_v5_patch.py", "PointNetTransformerSegFast"),
}

PNPP_KEYS = [
    "sa1_npoint", "sa1_radius", "sa1_nsample",
    "sa2_npoint", "sa2_radius", "sa2_nsample",
    "sa3_npoint", "sa3_radius", "sa3_nsample",
]
PNT_KEYS = [
    "d_model", "embed_hidden", "depth", "nhead", "dim_feedforward", "dropout",
    "use_pos_mlp", "pos_hidden", "norm_first", "activation",
    "head_hidden", "head_dropout", "token_subsample", "prop_k", "prop_chunk",
]


# ============================================================
# Datos: submuestreo (copia de la semántica de augmentation_and_split_paperlike_v3.py)
# ============================================================
def normalize_unit_sphere_np(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Igual que normalize_unit_sphere de los scripts: centra por media y divide por radio máximo."""
    x = x.astype(np.float32, copy=False)
    x = x - x.mean(axis=0, keepdims=True)
    r = max(float(np.linalg.norm(x, axis=1).max()), eps)
    return (x / r).astype(np.float32)


def subsample_nocap(points: np.ndarray, labels: np.ndarray, N: int, rng) -> Tuple[np.ndarray, np.ndarray]:
    """Muestreo uniforme a N puntos, sin ningún control de fondo."""
    n = points.shape[0]
    sel = rng.choice(n, N, replace=(n < N))
    return points[sel], labels[sel]


def subsample_with_cap(points, labels, N, cap_bg_frac, bg_id, rng):
    """
    Copia fiel de subsample_with_cap de augmentation_and_split_paperlike_v3.py
    (versión random del pipeline final). cap_bg_frac en [0,1].
    """
    points = np.asarray(points, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32).ravel()
    n = points.shape[0]
    if n == 0:
        return np.zeros((N, 3), np.float32), np.full((N,), bg_id, np.int32)

    idx_all = np.arange(n, dtype=np.int64)
    cap_bg_frac = max(0.0, min(1.0, float(cap_bg_frac)))
    idx_bg = idx_all[labels == bg_id]
    idx_fg = idx_all[labels != bg_id]

    max_bg = int(round(cap_bg_frac * N))
    take_bg = min(max_bg, idx_bg.size)
    rem = N - take_bg
    sel_bg = rng.choice(idx_bg, take_bg, replace=False) if take_bg > 0 else np.empty((0,), np.int64)

    if idx_fg.size > 0:
        sel_fg = rng.choice(idx_fg, rem, replace=(idx_fg.size < rem))
    else:
        sel_fg = rng.choice(idx_bg if idx_bg.size > 0 else idx_all, rem, replace=True)

    sel = np.concatenate([sel_bg, sel_fg], axis=0)
    if sel.shape[0] != N:
        sel = rng.choice(sel, N, replace=(sel.shape[0] < N))
    return points[sel], labels[sel]


def build_test_from_merged(Xm: np.ndarray, Ym: np.ndarray, N: int, seed: int,
                           cap_bg_frac: Optional[float], bg: int,
                           max_samples: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    M = Xm.shape[0] if max_samples is None else min(Xm.shape[0], int(max_samples))
    Xo = np.empty((M, N, 3), dtype=np.float32)
    Yo = np.empty((M, N), dtype=np.int64)
    for i in range(M):
        # RNG por fila: reproducible e independiente del orden/condición (permite pareado nocap vs cap)
        rng = np.random.default_rng([int(seed), int(i)])
        if cap_bg_frac is None:
            p, l = subsample_nocap(Xm[i], Ym[i], N, rng)
        else:
            p, l = subsample_with_cap(Xm[i], Ym[i], N, cap_bg_frac, bg, rng)
        Xo[i], Yo[i] = p, l
    return Xo, Yo


# ============================================================
# Métricas (réplica en numpy de _compute_metrics_from_logits de los scripts finales)
# ============================================================
EPS = 1e-8


def confusion(pred: np.ndarray, gt: np.ndarray, C: int) -> np.ndarray:
    idx = gt.astype(np.int64) * C + pred.astype(np.int64)
    return np.bincount(idx, minlength=C * C).reshape(C, C)  # filas = GT, columnas = pred


def macro_from_conf(conf: np.ndarray, bg: int, mask_gt_bg: bool) -> Tuple[float, float]:
    """
    F1 / IoU macro sobre clases != bg, omitiendo clases con tp+fp+fn == 0.
    mask_gt_bg=True  -> réplica de macro_metrics_no_bg (se descartan puntos con gt==bg).
    mask_gt_bg=False -> todos los puntos (bg puede aparecer como falso positivo).
    """
    C = conf.shape[0]
    cf = conf.copy()
    if mask_gt_bg:
        cf[bg, :] = 0
    f1s, ious = [], []
    for c in range(C):
        if c == bg:
            continue
        tp = cf[c, c]
        fp = cf[:, c].sum() - tp
        fn = cf[c, :].sum() - tp
        if tp + fp + fn == 0:
            continue
        f1s.append(2.0 * tp / (2.0 * tp + fp + fn + EPS))
        ious.append(tp / (tp + fp + fn + EPS))
    if not f1s:
        return 0.0, 0.0
    return float(np.mean(f1s)), float(np.mean(ious))


def binary_from_conf(conf: np.ndarray, cls: int, bg: int, mask_gt_bg: bool) -> Tuple[float, float, float]:
    """Una clase vs resto: (acc, f1, iou). mask_gt_bg replica d21_metrics_binary(include_bg=False)."""
    cf = conf.copy()
    if mask_gt_bg:
        cf[bg, :] = 0
    total = cf.sum()
    if total == 0:
        return 0.0, 0.0, 0.0
    tp = cf[cls, cls]
    fp = cf[:, cls].sum() - tp
    fn = cf[cls, :].sum() - tp
    tn = total - tp - fp - fn
    acc = (tp + tn) / (tp + tn + fp + fn + EPS)
    f1 = 2.0 * tp / (2.0 * tp + fp + fn + EPS)
    iou = tp / (tp + fp + fn + EPS)
    return float(acc), float(f1), float(iou)


TEETH: List[Tuple[str, int]] = []   # [(nombre, idx_interno)], se llena desde --teeth


def parse_teeth(spec: Optional[str]) -> List[Tuple[str, int]]:
    """'d11:1,d21:8,d22:9' -> [('d11',1),('d21',8),('d22',9)]"""
    out = []
    for tok in (spec or "").split(","):
        tok = tok.strip()
        if ":" in tok:
            name, idx = tok.split(":", 1)
            out.append((name.strip(), int(idx)))
    return out


def sample_metrics(pred: np.ndarray, gt: np.ndarray, C: int, bg: int, d21: int) -> Dict[str, float]:
    pred = pred.reshape(-1)
    gt = gt.reshape(-1)
    conf = confusion(pred, gt, C)

    acc_all = float((pred == gt).mean())
    m = gt != bg
    acc_no_bg = float((pred[m] == gt[m]).mean()) if m.any() else 0.0

    f1m, ioum = macro_from_conf(conf, bg, mask_gt_bg=True)
    d21_acc, d21_f1, d21_iou = binary_from_conf(conf, d21, bg, mask_gt_bg=True)
    d21_bin_acc_all, _, _ = binary_from_conf(conf, d21, bg, mask_gt_bg=False)

    f1m_wb, _ = macro_from_conf(conf, bg, mask_gt_bg=False)
    _, d21_f1_wb, _ = binary_from_conf(conf, d21, bg, mask_gt_bg=False)

    teeth_vals = {}
    for name, idx in TEETH:
        _, f_l, i_l = binary_from_conf(conf, idx, bg, mask_gt_bg=True)    # como la tesis (excluye gt==bg)
        _, f_s, i_s = binary_from_conf(conf, idx, bg, mask_gt_bg=False)   # estricta (cuenta bg como FP)
        teeth_vals[f"tooth_{name}_f1"] = f_l
        teeth_vals[f"tooth_{name}_iou"] = i_l
        teeth_vals[f"tooth_{name}_f1_withbg"] = f_s
        teeth_vals[f"tooth_{name}_iou_withbg"] = i_s

    return {
        **teeth_vals,
        "acc_all": acc_all,
        "acc_no_bg": acc_no_bg,
        "f1_macro": f1m,
        "iou_macro": ioum,
        "d21_acc": d21_acc,
        "d21_f1": d21_f1,
        "d21_iou": d21_iou,
        "d21_bin_acc_all": d21_bin_acc_all,
        "pred_bg_frac": float((pred == bg).mean()),
        # EXTRA (no están en la tesis): incluyen bg como falso positivo
        "f1_macro_withbg": f1m_wb,
        "d21_f1_withbg": d21_f1_wb,
        # contexto de la muestra
        "gt_bg_frac": float((gt == bg).mean()),
        "n_d21_gt": int((gt == d21).sum()),
    }, conf


METRIC_KEYS = [
    "f1_macro", "iou_macro", "d21_f1", "d21_iou", "d21_acc", "acc_no_bg",
    "acc_all", "d21_bin_acc_all", "pred_bg_frac", "f1_macro_withbg", "d21_f1_withbg",
]


def bootstrap_ci(v: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ============================================================
# Evaluación de un test (X [M,N,3], Y [M,N]) con una función de predicción
# ============================================================
def evaluate_test(X: np.ndarray, Y: np.ndarray, predict: Callable[[np.ndarray], np.ndarray],
                  C: int, bg: int, d21: int, tag: str, normalize: bool = True,
                  save_preds: bool = False, verbose: bool = True):
    M = X.shape[0]
    rows, ignored = [], []
    conf_total = np.zeros((C, C), dtype=np.int64)
    preds_store = [] if save_preds else None
    t0 = time.time()

    for i in range(M):
        gt = np.asarray(Y[i]).astype(np.int64)
        vals = np.unique(gt)
        only_bg = (len(vals) == 1 and int(vals[0]) == int(bg))
        xyz = normalize_unit_sphere_np(X[i]) if normalize else X[i].astype(np.float32)

        if only_bg:
            ignored.append(i)
            if save_preds:
                preds_store.append(np.full(gt.shape, -1, dtype=np.int16))
            continue

        pred = predict(xyz)
        met, conf = sample_metrics(pred, gt, C, bg, d21)
        met["row"] = i
        rows.append(met)
        conf_total += conf
        if save_preds:
            preds_store.append(pred.astype(np.int16))

        if verbose and (len(rows) % 20 == 0):
            print(f"  [{tag}] {len(rows)} muestras válidas ({time.time()-t0:.0f}s)", flush=True)

    n_valid = len(rows)
    summary = {"n_total": int(M), "n_valid": int(n_valid), "ignored_rows": ignored}
    for k in METRIC_KEYS:
        v = np.array([r[k] for r in rows], dtype=np.float64)
        summary[k] = float(v.mean()) if v.size else float("nan")
        summary[k + "_std_samples"] = float(v.std(ddof=1)) if v.size > 1 else 0.0
        lo, hi = bootstrap_ci(v)
        summary[k + "_ci95_lo"], summary[k + "_ci95_hi"] = lo, hi
    summary["gt_bg_frac_mean"] = float(np.mean([r["gt_bg_frac"] for r in rows])) if rows else float("nan")
    if rows:
        for k in [k for k in rows[0] if k.startswith("tooth_")]:
            v = np.array([r[k] for r in rows], dtype=np.float64)
            summary[k] = float(v.mean())
            summary[k + "_std_samples"] = float(v.std(ddof=1)) if v.size > 1 else 0.0
    return summary, rows, conf_total, preds_store


def standard_from_conf(conf: np.ndarray, bg: int) -> Dict[str, float]:
    """
    Métricas «estándar» de segmentación de nubes de puntos, sobre la matriz de confusión
    ACUMULADA de todas las muestras válidas (todos los puntos juntos, no promedio por muestra):
      - oa_all:                accuracy sobre todos los puntos (overall accuracy)
      - miou_all_classes:      IoU medio sobre TODAS las clases, incluido el fondo (estilo S3DIS)
      - miou_teeth_withbg:     IoU medio sobre clases != bg, contando el fondo como falso positivo
      - miou_teeth_nobgFP:     igual pero excluyendo puntos con gt==bg (como la tesis, pero acumulado)
      - mean_class_acc_all:    recall medio por clase (todas las clases con soporte)
      - iou_bg:                IoU de la clase fondo
    Las clases con tp+fp+fn == 0 (ausentes en gt y pred) se omiten del promedio.
    """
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
    """Métricas por clase sobre la matriz acumulada (todas las muestras válidas)."""
    C = conf.shape[0]
    out = []
    for c in range(C):
        tp = conf[c, c]
        fn = conf[c, :].sum() - tp
        fp_all = conf[:, c].sum() - tp                      # incluye bg como fuente de FP
        fp_fg = conf[[g for g in range(C) if g not in (c, bg)], c].sum() if C > 2 else 0  # sin gt==bg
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


# ============================================================
# Modelo (torch se importa solo aquí, para poder probar el resto sin torch)
# ============================================================
def load_module_from_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_kwargs(model_name: str, meta: dict, C: int, override: dict) -> dict:
    kw = {"num_classes": int(C)}
    if model_name == "pointnet":
        kw["dropout"] = float(meta.get("dropout", 0.5))
    elif model_name == "pointnetpp":
        kw["dropout"] = float(meta.get("dropout", 0.5))
        for k in PNPP_KEYS:
            if k in meta:
                kw[k] = meta[k]
        kw["use_bn"] = True
    elif model_name == "dgcnn":
        kw["k"] = int(meta.get("k", 20))
        kw["emb_dims"] = int(meta.get("emb_dims", 1024))
        kw["dropout"] = float(meta.get("dropout", 0.5))
        kw["knn_chunk_size"] = int(meta.get("knn_chunk_size", 1024))
    elif model_name == "pntransformer":
        for k in PNT_KEYS:
            if k in meta:
                kw[k] = meta[k]
        for b in ("use_pos_mlp", "norm_first"):
            if b in kw:
                kw[b] = bool(kw[b])
    kw.update(override or {})
    return kw


def load_state_flexible(model, ckpt_path: Path, device):
    import torch
    try:
        obj = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    except TypeError:  # torch viejo sin weights_only
        obj = torch.load(str(ckpt_path), map_location=device)
    if isinstance(obj, dict):
        for key in ("model_state", "model", "state_dict"):
            if key in obj and isinstance(obj[key], dict):
                model.load_state_dict(obj[key], strict=True)
                return {"format": key, "epoch": obj.get("epoch", None)}
        try:
            model.load_state_dict(obj, strict=True)
            return {"format": "raw_state_dict", "epoch": None}
        except Exception:
            pass
    raise RuntimeError(f"No pude interpretar el checkpoint {ckpt_path} (esperaba 'model', 'model_state' o state_dict puro).")


def make_predictor(args, meta: dict, C: int):
    import torch
    scripts_dir = Path(args.scripts_dir)
    fname, cname = MODEL_SPECS[args.model]
    mod = load_module_from_file(scripts_dir / fname, f"_thesis_{args.model}")
    cls = getattr(mod, cname)

    override = json.loads(args.model_kwargs) if args.model_kwargs else {}
    kw = build_kwargs(args.model, meta, C, override)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = cls(**kw).to(device)
    info = load_state_flexible(model, Path(args.ckpt), device)
    model.eval()
    print(f"[model] {args.model} ({cname} de {fname}) | kwargs={kw} | ckpt={info} | device={device}")

    @torch.no_grad()
    def predict(xyz_np: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(xyz_np, dtype=np.float32)
        try:
            x = torch.from_numpy(arr)
        except TypeError:  # torch/numpy incompatibles en el entorno: puente por listas
            x = torch.tensor(arr.tolist(), dtype=torch.float32)
        x = x.unsqueeze(0).to(device)
        logits = model(x)  # [1,N,C]
        out = logits.argmax(dim=-1)[0].detach().cpu()
        try:
            return np.asarray(out.tolist(), dtype=np.int64)
        except Exception:
            return np.asarray(out.tolist(), dtype=np.int64)

    def reseed(seed: int):
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    return predict, reseed, {"kwargs": kw, "ckpt_info": info, "device": str(device)}


# ============================================================
# Salidas
# ============================================================
def write_csv(path: Path, rows: List[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def family_of(tag: str) -> str:
    return tag.split("_seed")[0]


def aggregate_families(results: Dict[str, dict]) -> Dict[str, dict]:
    fam: Dict[str, List[dict]] = {}
    for tag, s in results.items():
        fam.setdefault(family_of(tag), []).append(s)
    agg = {}
    for f, lst in fam.items():
        a = {"n_runs": len(lst), "n_valid_mean": float(np.mean([s["n_valid"] for s in lst]))}
        for k in METRIC_KEYS:
            vals = np.array([s[k] for s in lst], dtype=np.float64)
            a[k + "_mean"] = float(vals.mean())
            a[k + "_sd_between_seeds"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        agg[f] = a
    return agg


def paired_diff(rows_a: List[dict], rows_b: List[dict], key: str) -> Optional[dict]:
    """Diferencia pareada (b - a) por fila, sobre filas válidas en ambos tests."""
    da = {r["row"]: r[key] for r in rows_a}
    db = {r["row"]: r[key] for r in rows_b}
    common = sorted(set(da) & set(db))
    if len(common) < 2:
        return None
    d = np.array([db[r] - da[r] for r in common], dtype=np.float64)
    lo, hi = bootstrap_ci(d)
    out = {"n_pairs": len(common), "mean_diff": float(d.mean()), "ci95_lo": lo, "ci95_hi": hi}
    try:
        from scipy.stats import wilcoxon
        if np.any(d != 0):
            out["wilcoxon_p"] = float(wilcoxon(d).pvalue)
    except Exception:
        pass
    return out


def write_markdown(path: Path, args, agg: Dict[str, dict], results: Dict[str, dict], paired: dict):
    L = []
    L.append(f"# Inferencia sin control de fondo — {args.model}\n")
    L.append(f"- checkpoint: `{args.ckpt}`\n- N = {args.N}, semillas de submuestreo: {args.seeds}\n")
    L.append("| condición | runs | n válidas | F1 macro | IoU macro | F1 d21 | IoU d21 | acc sin bg | acc total | pred bg frac | F1 macro (con bg) | F1 d21 (con bg) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f, a in agg.items():
        L.append(
            f"| {f} | {a['n_runs']} | {a['n_valid_mean']:.0f} | "
            f"{a['f1_macro_mean']:.4f} | {a['iou_macro_mean']:.4f} | {a['d21_f1_mean']:.4f} | {a['d21_iou_mean']:.4f} | "
            f"{a['acc_no_bg_mean']:.4f} | {a['acc_all_mean']:.4f} | {a['pred_bg_frac_mean']:.4f} | "
            f"{a['f1_macro_withbg_mean']:.4f} | {a['d21_f1_withbg_mean']:.4f} |"
        )
    L.append("\n## Métricas estándar (matriz de confusión acumulada sobre todo el test)\n")
    L.append("| condición | OA (todos los puntos) | mIoU todas las clases (incl. fondo) | mIoU dientes (cuenta fondo como FP) | mIoU dientes (excluye gt fondo, como tesis) | mAcc por clase | IoU fondo |")
    L.append("|---|---|---|---|---|---|---|")
    for tag, r in results.items():
        t = r.get("standard_accumulated")
        if t:
            L.append(f"| {tag} | {t['oa_all']:.4f} | {t['miou_all_classes']:.4f} | {t['miou_teeth_withbg']:.4f} | "
                     f"{t['miou_teeth_nobgFP']:.4f} | {t['mean_class_acc_all']:.4f} | {t['iou_bg']:.4f} |")
    L.append("\nF1/IoU/d21 de la tesis EXCLUYEN los puntos con etiqueta fondo (gt==bg); las columnas «con bg» son extra y sí los cuentan como posibles falsos positivos.\n")
    if paired:
        L.append("## Diferencias pareadas (misma muestra, misma semilla)\n")
        L.append("| comparación | métrica | n pares | diferencia media | IC95% bootstrap | Wilcoxon p |")
        L.append("|---|---|---|---|---|---|")
        for name, d in paired.items():
            for k, v in d.items():
                L.append(f"| {name} | {k} | {v['n_pairs']} | {v['mean_diff']:+.4f} | [{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}] | {v.get('wilcoxon_p', float('nan')):.4g} |")
    path.write_text("\n".join(L), encoding="utf-8")


# ============================================================
# Main
# ============================================================
def run(args, predict: Callable, reseed: Callable, meta: dict, extra_info: dict):
    C = int(args.num_classes if args.num_classes is not None else meta.get("num_classes", 15))
    bg = int(args.bg_index if args.bg_index is not None else meta.get("bg_index", 0))
    d21 = int(args.d21_internal if args.d21_internal is not None else meta.get("d21_internal", 8))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[setup] C={C} bg={bg} d21={d21} N={args.N} out={out_dir}")

    results: Dict[str, dict] = {}
    rows_by_tag: Dict[str, List[dict]] = {}
    confs: Dict[str, np.ndarray] = {}

    def do_eval(tag, X, Y):
        reseed(args.torch_seed)
        print(f"[eval] {tag}: X={X.shape}")
        s, rows, conf, preds = evaluate_test(X, Y, predict, C, bg, d21, tag,
                                             normalize=not args.no_normalize, save_preds=args.save_preds)
        results[tag] = s
        rows_by_tag[tag] = rows
        confs[tag] = conf
        write_csv(out_dir / f"per_sample_{tag}.csv", rows)
        write_csv(out_dir / f"per_class_{tag}.csv", per_class_from_conf(conf, bg))
        std = standard_from_conf(conf, bg)
        results[tag]["standard_accumulated"] = std
        print(f"       [estándar, acumulado] OA={std['oa_all']:.4f} mIoU(todas, con bg)={std['miou_all_classes']:.4f} "
              f"mIoU(dientes, conBg)={std['miou_teeth_withbg']:.4f} mIoU(dientes, tesis)={std['miou_teeth_nobgFP']:.4f} "
              f"mAcc={std['mean_class_acc_all']:.4f} IoU_bg={std['iou_bg']:.4f}")
        if args.save_preds:
            np.savez_compressed(out_dir / f"preds_{tag}.npz", pred=np.stack(preds), gt=Y.astype(np.int16))
        print(f"       n_valid={s['n_valid']}/{s['n_total']} ignoradas={s['ignored_rows']} | "
              f"F1macro={s['f1_macro']:.4f} F1d21={s['d21_f1']:.4f} IoUmacro={s['iou_macro']:.4f} "
              f"acc_all={s['acc_all']:.4f} pred_bg={s['pred_bg_frac']:.4f}")
        if TEETH:
            trows = []
            for name, idx in TEETH:
                trows.append({
                    "tooth": name, "class_idx": idx,
                    "f1_tesis": s[f"tooth_{name}_f1"], "f1_estricta_conBg": s[f"tooth_{name}_f1_withbg"],
                    "iou_tesis": s[f"tooth_{name}_iou"], "iou_estricta_conBg": s[f"tooth_{name}_iou_withbg"],
                })
            write_csv(out_dir / f"teeth_{tag}.csv", trows)
            print("       [dientes] F1 tesis -> F1 estricta (conBg) | IoU tesis -> IoU estricta")
            for r in trows:
                print(f"         {r['tooth']:>4s}: F1 {r['f1_tesis']:.4f} -> {r['f1_estricta_conBg']:.4f} | "
                      f"IoU {r['iou_tesis']:.4f} -> {r['iou_estricta_conBg']:.4f}")

    # (1) test original de la tesis (con cap) — verificación de reproducción
    if args.capped_dir:
        d = Path(args.capped_dir)
        X = np.load(d / f"X_{args.split}.npz")["X"].astype(np.float32)
        Y = np.load(d / f"Y_{args.split}.npz")["Y"].astype(np.int64)
        if args.start or args.max_samples:
            end = None if not args.max_samples else args.start + args.max_samples
            X, Y = X[args.start: end], Y[args.start: end]
        do_eval("ref_capped" if args.split == "test" else f"ref_{args.split}", X, Y)

    # (2) tests construidos desde el merged de 200k
    if args.merged_dir:
        d = Path(args.merged_dir)
        Xm = np.load(d / f"X_{args.split}.npz")["X"]
        Ym = np.load(d / f"Y_{args.split}.npz")["Y"]
        print(f"[merged] {args.split}: X={Xm.shape} Y={Ym.shape} | bg natural = {(Ym == bg).mean()*100:.2f}%")
        for seed in args.seeds:
            if args.cap_bg is not None:
                Xc, Yc = build_test_from_merged(Xm, Ym, args.N, seed, args.cap_bg, bg, args.max_samples)
                do_eval(f"merged_cap{args.cap_bg:g}_seed{seed}", Xc, Yc)
            Xn, Yn = build_test_from_merged(Xm, Ym, args.N, seed, None, bg, args.max_samples)
            print(f"[merged] seed={seed} nocap: bg tras submuestreo = {(Yn == bg).mean()*100:.2f}%")
            do_eval(f"merged_nocap_seed{seed}", Xn, Yn)

    agg = aggregate_families(results)

    # pareados: nocap vs cap (mismo merged, misma semilla)
    paired = {}
    for seed in args.seeds:
        a = f"merged_cap{args.cap_bg:g}_seed{seed}" if args.cap_bg is not None else None
        b = f"merged_nocap_seed{seed}"
        if a in rows_by_tag and b in rows_by_tag:
            paired[f"nocap - cap{args.cap_bg:g} (seed {seed})"] = {
                k: pd for k in ("f1_macro", "d21_f1", "d21_iou", "acc_all")
                if (pd := paired_diff(rows_by_tag[a], rows_by_tag[b], k))
            }
    if "ref_capped" in rows_by_tag and args.seeds:
        b = f"merged_nocap_seed{args.seeds[0]}"
        if b in rows_by_tag:
            paired[f"nocap (seed {args.seeds[0]}) - ref_capped"] = {
                k: pd for k in ("f1_macro", "d21_f1", "d21_iou", "acc_all")
                if (pd := paired_diff(rows_by_tag["ref_capped"], rows_by_tag[b], k))
            }

    payload = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "model_info": extra_info,
        "runs": results,
        "families": agg,
        "paired": paired,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(out_dir / "summary.md", args, agg, results, paired)

    print("\n================ RESUMEN ================")
    for f, a in agg.items():
        print(f"{f:28s} runs={a['n_runs']}  F1macro={a['f1_macro_mean']:.4f}  F1d21={a['d21_f1_mean']:.4f}  "
              f"IoUmacro={a['iou_macro_mean']:.4f}  acc_all={a['acc_all_mean']:.4f}  "
              f"F1macro(conBg)={a['f1_macro_withbg_mean']:.4f}  F1d21(conBg)={a['d21_f1_withbg_mean']:.4f}")
    print(f"\n[OK] Resultados en {out_dir}  (summary.md / summary.json / per_sample_*.csv / per_class_*.csv)")


def selftest(args):
    """Prueba del pipeline numérico con datos sintéticos y un predictor falso (sin torch)."""
    import tempfile
    rng = np.random.default_rng(0)
    C, bg, d21, P, M = 15, 0, 8, 20000, 12
    Xm = rng.normal(size=(M, P, 3)).astype(np.float32)
    Ym = np.zeros((M, P), dtype=np.int32)
    for i in range(M - 2):  # las 2 últimas: solo fondo
        k = int(rng.integers(500, 3000))
        Ym[i, :k] = rng.integers(1, C, size=k)
        Ym[i, : k // 4] = d21
    tmp = Path(tempfile.mkdtemp())
    np.savez_compressed(tmp / "X_test.npz", X=Xm)
    np.savez_compressed(tmp / "Y_test.npz", Y=Ym)

    # predictor falso: usa la etiqueta verdadera con 10% de ruido (a través de un diccionario por punto)
    lookup = {}

    def fake_predict(xyz):
        n = xyz.shape[0]
        pred = rng.integers(0, C, size=n)
        keep = rng.random(n) < 0.9
        pred = np.where(keep, 0, pred)
        return pred.astype(np.int64)

    args.merged_dir = str(tmp)
    args.capped_dir = None
    args.cap_bg = 0.8
    args.seeds = [1, 2]
    args.N = 4096
    args.out_dir = str(tmp / "out")
    args.num_classes, args.bg_index, args.d21_internal = C, bg, d21
    run(args, fake_predict, lambda s: None, {}, {"selftest": True})
    print("[selftest] OK ->", args.out_dir)


def parse_args():
    ap = argparse.ArgumentParser(description="Inferencia de un checkpoint sobre test SIN control de fondo.")
    ap.add_argument("--model", choices=list(MODEL_SPECS.keys()))
    ap.add_argument("--ckpt", type=str)
    ap.add_argument("--run_meta", type=str, default=None, help="run_meta.json (por defecto, junto al checkpoint)")
    ap.add_argument("--model_kwargs", type=str, default=None, help="JSON para sobreescribir kwargs del modelo")
    ap.add_argument("--scripts_dir", type=str, default=str(Path(__file__).resolve().parent))

    ap.add_argument("--merged_dir", type=str, default=None, help="merged_200000_safe_excl_wisdom_upper_only (X_test.npz con 200k pts)")
    ap.add_argument("--capped_dir", type=str, default=None, help="dataset 8192 de la tesis (X_test.npz con cap_bg 0.8) para verificar reproducción")
    ap.add_argument("--cap_bg", type=float, default=None, help="si se da (ej. 0.8) también evalúa el merged CON cap, pareado con nocap")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test",
                    help="split a evaluar, tanto en --capped_dir como en --merged_dir (modo eval). val = validación sin control de fondo")
    ap.add_argument("--start", type=int, default=0,
                    help="fila inicial al evaluar --capped_dir (train: 0-759 originales, 760-1519 aug1, 1520-2279 aug2)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--N", type=int, default=8192)

    ap.add_argument("--num_classes", type=int, default=None)
    ap.add_argument("--bg_index", type=int, default=None)
    ap.add_argument("--d21_internal", type=int, default=None)
    ap.add_argument("--teeth", type=str, default="d11:1,d21:8,d22:9",
                    help="dientes a reportar en versión tesis y estricta (nombre:idx_interno, separados por coma)")
    ap.add_argument("--no_normalize", action="store_true", help="NO normalizar a esfera unitaria (por defecto sí, como en entrenamiento)")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--torch_seed", type=int, default=42)
    ap.add_argument("--max_samples", type=int, default=None, help="limitar muestras (prueba rápida)")
    ap.add_argument("--save_preds", action="store_true", help="guardar predicciones por punto (npz)")
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--selftest", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    TEETH[:] = parse_teeth(args.teeth)
    if args.selftest:
        selftest(args)
        return

    if not (args.model and args.ckpt):
        sys.exit("Faltan --model y --ckpt (o usa --selftest).")
    if not (args.merged_dir or args.capped_dir):
        sys.exit("Indica al menos --merged_dir (test sin cap) y/o --capped_dir (test original).")

    meta_path = Path(args.run_meta) if args.run_meta else Path(args.ckpt).parent / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if not meta:
        print(f"[warn] no encontré run_meta.json en {meta_path}; uso defaults / --model_kwargs")

    if args.out_dir is None:
        args.out_dir = str(Path("outputs") / "inference_sin_cap" / f"{args.model}_{Path(args.ckpt).parent.name}")

    C = int(args.num_classes if args.num_classes is not None else meta.get("num_classes", 15))
    predict, reseed, info = make_predictor(args, meta, C)
    run(args, predict, reseed, meta, info)


if __name__ == "__main__":
    main()
