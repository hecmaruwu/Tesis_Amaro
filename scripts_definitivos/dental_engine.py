#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dental_engine.py  (SIN torch)

Toda la lógica de entrenamiento/evaluación que no necesita tensores:
  datos (npz + index estricto + normalización numpy), bucle de épocas, selección del mejor modelo,
  early stopping, reanudación, reportes de test, exportación de inferencia.

El único contacto con torch es el objeto `engine` (ver dental_torch.TorchEngine) con esta interfaz:

    engine.set_train() / engine.set_eval()
    engine.train_batch(xyz[B,N,3] f32, y[B,N] i64)        -> (pred[B,N] i64, loss_sum: float, w_sum: float)
    engine.eval_batch(xyz, y, seed: int)                  -> (pred, loss_sum, w_sum)   # determinista dado seed
    engine.step_scheduler();  engine.current_lr() -> float
    engine.save(path, extra: dict);  engine.load(path) -> extra: dict

`loss_sum` = suma ponderada de la CE por punto, `w_sum` = suma de pesos de clase de esos puntos
(así la pérdida de una época es el cociente exacto, independiente del batch).
Probado con un motor numpy en tests/test_engine.py.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

import dental_metrics as dm
import dental_trace as dt
import dental_history as dh
import dental_plots as dp

SPLITS = ("train", "val", "test")


# ======================================================================================
# Datos
# ======================================================================================
def normalize_unit_sphere_np(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """x [B,N,3]: centra cada muestra y divide por su radio máximo (igual que normalize_unit_sphere de torch)."""
    x = x.astype(np.float32, copy=False)
    x = x - x.mean(axis=1, keepdims=True)
    r = np.linalg.norm(x, axis=2).max(axis=1)
    r = np.maximum(r, eps).astype(np.float32)
    return (x / r[:, None, None]).astype(np.float32, copy=False)


class SplitData:
    def __init__(self, data_dir, split: str, normalize: bool = True, index_rows: Optional[List[Dict[str, str]]] = None):
        data_dir = Path(data_dir)
        self.split = split
        with np.load(data_dir / f"X_{split}.npz") as d:
            self.X = d["X"].astype(np.float32, copy=False)
        with np.load(data_dir / f"Y_{split}.npz") as d:
            self.Y = d["Y"].astype(np.int64, copy=False)
        if self.X.ndim != 3 or self.X.shape[-1] != 3 or self.Y.ndim != 2:
            raise ValueError(f"{split}: forma inesperada X={self.X.shape} Y={self.Y.shape}")
        if self.X.shape[:2] != self.Y.shape:
            raise ValueError(f"{split}: X {self.X.shape} y Y {self.Y.shape} no calzan")
        self.normalize = bool(normalize)
        self.rows = index_rows

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def get(self, ids: Sequence[int]):
        ids = np.asarray(ids, dtype=np.int64)
        x = self.X[ids]
        if self.normalize:
            x = normalize_unit_sphere_np(x)
        return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(self.Y[ids], dtype=np.int64)

    def row_meta(self, i: int) -> Dict[str, str]:
        return self.rows[int(i)] if self.rows else {}

    def original_ids(self) -> np.ndarray:
        """Filas que no son copias aumentadas (si hay index); si no, todas."""
        if not self.rows:
            return np.arange(len(self))
        return np.array([i for i, r in enumerate(self.rows) if str(r.get("aug_id", "0")) in ("0", "")], dtype=np.int64)


def load_data(data_dir, normalize: bool = True, allow_no_index: bool = False, log=print,
              splits: Sequence[str] = SPLITS) -> Dict[str, SplitData]:
    data_dir = Path(data_dir)
    out: Dict[str, SplitData] = {}
    for s in splits:
        sd = SplitData(data_dir, s, normalize=normalize)
        try:
            sd.rows = dt.load_index_strict(data_dir, s, len(sd))
        except dt.TraceabilityError as e:
            if not allow_no_index:
                raise SystemExit(f"[TRAZABILIDAD] {e}")
            log(f"[WARN] {s}: sin index válido ({str(e).splitlines()[0]}); se seguirá SIN nombres de caso (--allow_no_index)")
            sd.rows = None
        out[s] = sd
    return out


def class_info(data: Dict[str, SplitData]) -> Dict[str, Any]:
    ys = [data[s].Y for s in data]
    return {"C": int(max(int(y.max()) for y in ys)) + 1,
            "bg_frac": {s: float((data[s].Y == 0).mean()) for s in data}}


# ======================================================================================
# Evaluación
# ======================================================================================
class MetricCfg:
    def __init__(self, C: int, bg: int, d21: int, teeth: Sequence = ()):
        self.C, self.bg, self.d21, self.teeth = int(C), int(bg), int(d21), list(teeth)

    def acc(self) -> dm.EpochAccumulator:
        return dm.EpochAccumulator(self.C, self.bg, self.d21, self.teeth)


def evaluate(engine, sd: SplitData, mc: MetricCfg, eval_bs: int = 1, eval_seed: int = 1234,
             ids: Optional[Sequence[int]] = None, pred_store: Optional[list] = None) -> dm.EpochAccumulator:
    """Evaluación determinista: la semilla de cada batch depende de la fila (no del orden ni del azar global)."""
    ids = np.arange(len(sd)) if ids is None else np.asarray(ids, dtype=np.int64)
    acc = mc.acc()
    engine.set_eval()
    for s in range(0, len(ids), int(eval_bs)):
        b = ids[s:s + int(eval_bs)]
        xyz, y = sd.get(b)
        pred, loss_sum, w_sum = engine.eval_batch(xyz, y, int(eval_seed) + int(b[0]))
        acc.add(pred, y, loss_sum, w_sum, row_ids=b)
        if pred_store is not None:
            pred_store.append((b.copy(), np.asarray(pred).astype(np.int16)))
    return acc


# ======================================================================================
# Entrenamiento
# ======================================================================================
def cfg_fingerprint(cfg, data: Dict[str, SplitData]) -> str:
    keys = ["model", "epochs", "batch_size", "lr", "weight_decay", "seed", "bg_weight", "grad_clip", "use_amp",
            "select_metric", "no_normalize", "d21_internal", "bg_index", "arch"]
    d = {k: getattr(cfg, k, None) for k in keys}
    d["shapes"] = {s: list(data[s].X.shape) for s in data}
    d["index"] = {s: (dt.fingerprint(data[s].rows) if data[s].rows else "") for s in data}
    return hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def fit(engine, data: Dict[str, SplitData], mc: MetricCfg, cfg, out_dir, log=print):
    out_dir = Path(out_dir)
    best_path, last_path = out_dir / "best.pt", out_dir / "last.pt"
    tr, va = data["train"], data["val"]
    fp = cfg_fingerprint(cfg, data)
    neighbors = [n for n, _ in mc.teeth]
    start, best_epoch, best_val, bad = 1, -1, float("-inf"), 0

    resume = bool(getattr(cfg, "resume", False)) and last_path.exists()
    logger = dh.HistoryLogger(out_dir, neighbors, resume=resume)
    if resume:
        extra = engine.load(last_path)
        if extra.get("cfg_fp") != fp:
            raise SystemExit("[RESUME] last.pt fue creado con otra configuración o dataset; no se reanuda "
                             "(borre last.pt o cambie --out_dir).")
        start = int(extra["epoch"]) + 1
        best_epoch, best_val, bad = int(extra["best_epoch"]), float(extra["best_value"]), int(extra.get("bad", 0))
        logger.truncate_to(int(extra["epoch"]))
        logger.best_epoch, logger.best_value = best_epoch, best_val
        log(f"[RESUME] desde la época {start} (mejor hasta ahora: época {best_epoch}, {cfg.select_metric}={best_val:.4f})")
    elif bool(getattr(cfg, "resume", False)):
        log("[RESUME] no hay last.pt: se entrena desde cero")

    n_te = int(getattr(cfg, "train_eval_n", 0))
    pool = tr.original_ids()
    sub = None
    if n_te > 0 and pool.size:
        sub = np.sort(np.random.default_rng(int(cfg.seed) + 7).choice(pool, size=min(n_te, pool.size), replace=False))

    E = int(cfg.epochs)
    t_all = time.time()
    for epoch in range(start, E + 1):
        t0 = time.time()
        order = np.random.default_rng(int(cfg.seed) * 1000 + epoch).permutation(len(tr))
        acc_tr = mc.acc()
        engine.set_train()
        n_batches = n_bad = 0
        for s in range(0, len(order), int(cfg.batch_size)):
            b = order[s:s + int(cfg.batch_size)]
            xyz, y = tr.get(b)
            pred, loss_sum, w_sum = engine.train_batch(xyz, y)
            n_batches += 1
            if not (math.isfinite(loss_sum) and math.isfinite(w_sum) and w_sum > 0):
                n_bad += 1                      # no contaminar la pérdida de la época con NaN/inf
                loss_sum, w_sum = 0.0, 0.0
            acc_tr.add(pred, y, loss_sum, w_sum, row_ids=b)
        if n_bad:
            log(f"[WARN] época {epoch}: {n_bad}/{n_batches} batches con pérdida no finita (se excluyen de la pérdida de la época)")
            if n_bad > max(1, int(0.05 * n_batches)):
                raise SystemExit(f"[NaN] época {epoch}: {n_bad} de {n_batches} batches con pérdida NaN/inf. Se detiene SIN guardar checkpoints "
                                 f"de esta época. Causas típicas: --use_amp (fp16) con este modelo, lr muy alto o datos con NaN. "
                                 f"Pruebe sin --use_amp y/o con --lr más bajo.")
        train_m = acc_tr.summary(filtered=True)
        val_m = evaluate(engine, va, mc, cfg.eval_batch_size, cfg.eval_seed).summary(filtered=True)
        if not math.isfinite(float(val_m.get("loss", 0.0))):
            raise SystemExit(f"[NaN] época {epoch}: pérdida de validación no finita (los pesos se corrompieron). Se detiene SIN guardar "
                             f"checkpoints de esta época. Pruebe sin --use_amp y/o con --lr más bajo.")
        te_m = evaluate(engine, tr, mc, cfg.eval_batch_size, cfg.eval_seed, sub).summary(filtered=True) if sub is not None else None
        engine.step_scheduler()
        lr_now = float(engine.current_lr())
        logger.log(epoch, train_m, val_m, lr_now, time.time() - t0, train_eval=te_m)
        if cfg.select_metric not in val_m:
            raise SystemExit(f"--select_metric '{cfg.select_metric}' no existe. Opciones: {sorted(k for k in val_m if isinstance(val_m[k], float))}")
        improved = logger.update_best(epoch, val_m[cfg.select_metric])
        if improved:
            bad = 0
            engine.save(best_path, {"epoch": epoch, "cfg_fp": fp, "select_metric": cfg.select_metric,
                                    "value": float(val_m[cfg.select_metric])})
        else:
            bad += 1
        engine.save(last_path, {"epoch": epoch, "best_epoch": logger.best_epoch, "best_value": logger.best_value,
                                "bad": bad, "cfg_fp": fp})
        msg = (f"[{epoch}/{E}] train loss={train_m['loss']:.4f} f1m={train_m['f1_macro']:.3f} | "
               f"val loss={val_m['loss']:.4f} f1m={val_m['f1_macro']:.3f} | d21 f1={val_m['d21_f1']:.3f}"
               f"{' *' if improved else ''}")
        if neighbors:
            msg += " | " + " ".join(f"{n}_f1={val_m.get(n + '_f1', 0.0):.3f}" for n in neighbors)
        log(msg)
        pat = int(getattr(cfg, "early_stop_patience", 0))
        if pat > 0 and bad >= pat:
            log(f"[EARLY STOP] {bad} épocas sin mejorar {cfg.select_metric} (mejor época {logger.best_epoch})")
            break
    logger.finalize(logger.best_epoch)
    log(f"[done] best_epoch={logger.best_epoch} best_val_{cfg.select_metric}={logger.best_value:.6f} "
        f"tiempo={dh.fmt_hms(time.time() - t_all)}")
    return logger.best_epoch, logger.best_value


# ======================================================================================
# Reportes finales
# ======================================================================================
PER_SAMPLE_COLS = ["acc_all", "acc_no_bg", "f1_macro", "iou_macro", "d21_acc", "d21_f1", "d21_iou", "d21_bin_acc_all",
                   "pred_bg_frac", "f1_macro_withbg", "d21_f1_withbg", "gt_bg_frac", "n_d21_gt"]


def write_per_sample_csv(path, acc: dm.EpochAccumulator, sd: SplitData) -> None:
    ps = acc.per_sample()
    teeth_cols = []
    for n, _ in acc.teeth:
        teeth_cols += [f"{n}_acc", f"{n}_f1", f"{n}_iou", f"{n}_bin_acc_all", f"{n}_f1_withbg", f"{n}_iou_withbg"]
    cols = ["row_i", "sample_name", "patient_id", "jaw", "valid"] + PER_SAMPLE_COLS + teeth_cols
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for k in range(ps["row_i"].shape[0]):
            ri = int(ps["row_i"][k]); meta = sd.row_meta(ri)
            w.writerow([ri, meta.get("sample_name", ""), meta.get("patient_id", ""), meta.get("jaw", ""), int(ps["valid"][k])]
                       + [float(ps[c][k]) for c in PER_SAMPLE_COLS + teeth_cols])


def final_reports(engine, data: Dict[str, SplitData], mc: MetricCfg, cfg, out_dir, best_epoch: int, log=print,
                  splits: Sequence[str] = ("val", "test"), load_ckpt="default"):
    """Escribe <split>_metrics.json, _metrics_filtered.json, _report.json, _per_sample.csv, _predictions.npz.
    load_ckpt: 'default' = out_dir/best.pt, una ruta = ese checkpoint, None = el engine ya trae los pesos."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if load_ckpt == "default":
        engine.load(out_dir / "best.pt")
    elif load_ckpt is not None:
        engine.load(load_ckpt)
    res = {}
    for split in splits:
        store: list = []
        acc = evaluate(engine, data[split], mc, cfg.eval_batch_size, cfg.eval_seed, pred_store=store)
        rep = acc.report(bootstrap=int(cfg.bootstrap), seed=int(cfg.seed))
        thesis, unf = dict(rep["thesis"]), dict(rep["unfiltered"])
        thesis["best_epoch"] = unf["best_epoch"] = int(best_epoch)
        pre = split
        dh.save_json(thesis, out_dir / f"{pre}_metrics_filtered.json")     # claves antiguas + extras
        dh.save_json(unf, out_dir / f"{pre}_metrics.json")
        dh.save_json(rep, out_dir / f"{pre}_report.json")
        write_per_sample_csv(out_dir / f"{pre}_per_sample.csv", acc, data[split])
        rid = np.concatenate([b for b, _ in store]); prd = np.concatenate([p for _, p in store], axis=0)
        names = [data[split].row_meta(int(r)).get("sample_name", "") for r in rid]
        np.savez_compressed(out_dir / f"{pre}_predictions.npz", row_i=rid, sample_name=np.array(names), pred=prd)
        if split == "test":
            dh.save_json({"ignored_rows": thesis["ignored_rows"], "n_valid": thesis["n_valid_samples"]},
                         out_dir / "ignored_test_samples.json")
        res[split] = rep
        log(f"[{pre.upper()}] n_valid={thesis['n_valid_samples']}/{thesis['n_samples']} f1_macro={thesis['f1_macro']:.4f} "
            f"iou_macro={thesis['iou_macro']:.4f} d21_f1={thesis['d21_f1']:.4f} d21_iou={thesis['d21_iou']:.4f}")
    return res


# ======================================================================================
# Inferencia exportable (npy + png + manifest) con nombres estrictos
# ======================================================================================
def _sanitize_tag(s: str, maxlen: int = 80) -> str:
    import re
    s = (s or "").strip().replace(" ", "_")
    s = re.sub(r"[^a-zA-Z0-9_\-\.]+", "", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:maxlen]


def export_inference(engine, sd: SplitData, mc: MetricCfg, cfg, out_dir, split: str, max_examples: int = 12,
                     rows: Optional[Sequence[int]] = None, subdir: str = "inference", log=print, png: bool = True):
    out_dir = Path(out_dir)
    root = out_dir / subdir
    d_all, d_err, d_21, d_pred = (root / n for n in ("inference_all", "inference_errors", "inference_d21", "predictions"))
    for d in (d_all, d_err, d_21, d_pred):
        d.mkdir(parents=True, exist_ok=True)
    engine.set_eval()
    manifest, ignored = [], []
    warn = lambda m: log(m)  # noqa: E731
    ids = list(range(len(sd))) if rows is None else [int(r) for r in rows]
    bad = [r for r in ids if not 0 <= r < len(sd)]
    if bad:
        raise ValueError(f"filas fuera de rango {bad}: el split '{split}' tiene {len(sd)} filas (0..{len(sd) - 1})")
    for ri in ids:
        if len(manifest) >= int(max_examples) and rows is None:
            break
        y0 = sd.Y[ri]
        if np.unique(y0).size == 1 and int(y0[0]) == mc.bg:          # only-bg: se ignora como en la tesis
            ignored.append(ri)
            continue
        xyz, y = sd.get([ri])
        pred, _, _ = engine.eval_batch(xyz, y, int(cfg.eval_seed) + ri)
        xyz_np, y_np, pr_np = xyz[0], y[0], pred[0]
        meta = sd.row_meta(ri)
        tag = f"{split}_row{ri}" + (("_" + _sanitize_tag(meta["sample_name"])) if meta.get("sample_name") else "")
        title = " | ".join([f"{split} row={ri}"] + [f"{k}={meta[k]}" for k in ("sample_name", "jaw", "path") if meta.get(k)])
        p_all, p_err, p_21 = d_all / f"{tag}.png", d_err / f"{tag}.png", d_21 / f"{tag}.png"
        p_x, p_g, p_p = d_pred / f"{tag}_xyz.npy", d_pred / f"{tag}_gt.npy", d_pred / f"{tag}_pred.npy"
        np.save(p_x, xyz_np.astype(np.float32, copy=False))
        np.save(p_g, y_np.astype(np.int64, copy=False))
        np.save(p_p, pr_np.astype(np.int64, copy=False))
        if png:
            dp.plot_pointcloud_all_classes(xyz_np, y_np, pr_np, p_all, mc.C, title, warn=warn)
            dp.plot_errors(xyz_np, y_np, pr_np, p_err, mc.bg, title, warn=warn)
            dp.plot_d21_focus(xyz_np, y_np, pr_np, p_21, mc.d21, mc.bg, title, warn=warn)
        manifest.append({"row_i": ri, "tag": tag, "sample_name": meta.get("sample_name", ""), "jaw": meta.get("jaw", ""),
                         "path": meta.get("path", ""), "png_all": str(p_all.relative_to(root)),
                         "png_errors": str(p_err.relative_to(root)), "png_d21": str(p_21.relative_to(root)),
                         "xyz_npy": str(p_x.relative_to(root)), "gt_npy": str(p_g.relative_to(root)),
                         "pred_npy": str(p_p.relative_to(root))})
    fields = ["row_i", "tag", "sample_name", "jaw", "path", "png_all", "png_errors", "png_d21", "xyz_npy", "gt_npy", "pred_npy"]
    with open(root / "inference_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(manifest)
    dh.save_json({"ignored_rows": ignored, "n_ignored": len(ignored), "n_rendered": len(manifest),
                  "infer_examples_requested": int(max_examples), "split": split,
                  "index_source": "index_<split>.csv del dataset (estricto)" if sd.rows else "SIN index"},
                 root / "ignored_inference_samples.json")
    log(f"[INFER] {len(manifest)} casos en {root}")
    return manifest
