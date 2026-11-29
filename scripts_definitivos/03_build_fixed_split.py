#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_build_fixed_split.py  -- ETAPA 3 definitiva

Construye el fixed_split (N puntos por muestra) desde un merged_* generado por 02_build_merged.py.

Qué reutiliza SIN cambios:  sampling_core_v3safe.py = copia byte a byte de
augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py (random / fps / fps_curvature / boundary_labels,
cap_bg, augmentation alineada, safe-resume). Con los mismos argumentos y semilla, los X/Y de salida son
idénticos a los de ese script (hay una prueba que lo comprueba).

Qué agrega este driver:
  1) index_{train,val,test}.csv se escribe AQUÍ (row_i, sample_name, patient_id, base_row, aug_id, augmented,
     source_split, source_row, sampling_method). Ya no hace falta create_traceability_indices_for_fixed_split.py.
  2) Cobertura (--ensure_coverage) se resuelve ANTES de aumentar, solo sobre muestras originales: nunca puede
     mover una copia aumentada a val/test; si mueve una muestra, sus copias aumentadas se descartan de train.
  3) Muestreo mixto:
       --sampling_method mixed_samples --mix_spec "random:0.25,fps:0.25,fps_curvature:0.25,boundary_labels:0.25"
            cada muestra se muestrea con UN método (cuotas exactas por split/aumento, asignación determinista);
       --sampling_method mixed_points  --mix_spec "fps:0.6,boundary_labels:0.4"
            dentro de cada muestra, la fracción indicada de los N puntos viene de cada método (pools disjuntos).
     --eval_sampling_method permite muestrear val/test con un método fijo distinto del de train.
  4) El cache de --use_safe_resume guarda una huella de la configuración; si cambian los parámetros y no se
     pasa --overwrite_resume_cache, se detiene (antes reutilizaba muestras viejas en silencio).
  5) Verificaciones al terminar: index vs arrays, coherencia punto-etiqueta de originales vs aumentadas
     (detecta el desalineamiento del v3 original), recomputo de filas al azar desde el merged, y las validaciones
     originales del core.
  6) --cleanup_resume_cache realmente borra el cache al terminar (en el original solo era un flag).

Ejemplo (el mismo de la tesis, con trazabilidad y aumentación alineada):
  python 03_build_fixed_split.py --dataset_dir merged_200k --out_dir fixed_split/8192/random_aug2 \
      --N 8192 --sampling_method random --cap_bg 0.8 --use_augmentation --augment_times 2 --seed 42
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sampling_core_v3safe as sc  # noqa: E402
import dental_trace as dt  # noqa: E402
import dental_audit as da  # noqa: E402

PURE_METHODS = ("random", "fps", "fps_curvature", "boundary_labels")
MIXED_METHODS = ("mixed_samples", "mixed_points")
SPLITS = ("train", "val", "test")


# ======================================================================================
# Muestreo mixto
# ======================================================================================
def parse_mix_spec(spec: Optional[str]) -> List[Tuple[str, float]]:
    """'fps:0.6,boundary_labels:0.4' -> [('fps',0.6),('boundary_labels',0.4)] (normalizado a suma 1)."""
    if not spec or not str(spec).strip():
        raise ValueError("--mix_spec es obligatorio con mixed_samples/mixed_points. Ej: 'fps:0.6,boundary_labels:0.4'")
    out: List[Tuple[str, float]] = []
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        sep = ":" if ":" in tok else "="
        if sep not in tok:
            raise ValueError(f"mix_spec: '{tok}' no tiene la forma metodo:fraccion")
        m, f = tok.split(sep, 1)
        m = m.strip().lower()
        if m not in PURE_METHODS:
            raise ValueError(f"mix_spec: método '{m}' inválido. Use {PURE_METHODS}")
        f = float(f)
        if not f > 0:
            raise ValueError(f"mix_spec: fracción de '{m}' debe ser > 0")
        out.append((m, f))
    if not out:
        raise ValueError("mix_spec vacío")
    names = [m for m, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(f"mix_spec: método repetido en {names}")
    tot = sum(f for _, f in out)
    return [(m, f / tot) for m, f in out]


def largest_remainder(n: int, fracs: Sequence[float]) -> List[int]:
    """Reparte n enteros según fracs (método del mayor resto); suma exacta n, determinista."""
    raw = [n * f for f in fracs]
    base = [int(np.floor(r)) for r in raw]
    rest = n - sum(base)
    order = sorted(range(len(fracs)), key=lambda k: (-(raw[k] - base[k]), k))
    for k in order[:rest]:
        base[k] += 1
    return base


def assign_methods(n: int, mix: List[Tuple[str, float]], rng: np.random.Generator) -> List[str]:
    counts = largest_remainder(int(n), [f for _, f in mix])
    pool: List[str] = []
    for (m, _), c in zip(mix, counts):
        pool += [m] * c
    perm = rng.permutation(len(pool))
    return [pool[int(i)] for i in perm]


def methods_for_block(method: str, n: int, mix: Optional[List[Tuple[str, float]]], seed: int, split_name: str,
                      aug_id: int) -> List[str]:
    """Método con el que se muestrea cada fila de un bloque (originales: aug_id=0)."""
    if method == "mixed_samples":
        rng = sc.np_rng(int(seed) + 31337 + 1000 * sc.split_seed_offset(split_name) + int(aug_id))
        return assign_methods(n, mix, rng)
    return [method] * int(n)


def kw_of(args) -> Dict[str, Any]:
    return dict(
        fps_pool_multiplier=float(args.fps_pool_multiplier), curvature_ratio=float(args.curvature_ratio),
        curvature_k=int(args.curvature_k), curvature_max_candidates=int(args.curvature_max_candidates),
        curvature_temperature=float(args.curvature_temperature),
        curvature_deterministic_top=bool(args.curvature_deterministic_top),
        boundary_ratio=float(args.boundary_ratio), boundary_k=int(args.boundary_k),
        boundary_max_candidates=int(args.boundary_max_candidates), boundary_fill_method=str(args.boundary_fill_method),
    )


def sample_mixed_points(points: np.ndarray, labels: np.ndarray, N: int, mix: List[Tuple[str, float]],
                        cap_bg_frac: Optional[float], bg_id: int, rng: np.random.Generator, kw: Dict[str, Any]):
    """N puntos = unión de submuestras disjuntas, una por método, en proporción mix. Devuelve (pts, labels)."""
    points = sc.sanitize_points(points)
    labels = sc.sanitize_labels(labels, points.shape[0])
    M = points.shape[0]
    avail = np.ones(M, dtype=bool)
    chosen: List[np.ndarray] = []
    counts = largest_remainder(int(N), [f for _, f in mix])
    for (m, _), nk in zip(mix, counts):
        if nk <= 0:
            continue
        pool = np.where(avail)[0]
        if pool.size == 0:
            break
        sub = sc.sample_indices_by_method(points[pool], labels[pool], int(min(nk, pool.size)), m, cap_bg_frac,
                                          int(bg_id), rng, **kw)
        g = pool[np.asarray(sub, dtype=np.int64)]
        g = sc.unique_preserve_order(g)
        avail[g] = False
        chosen.append(g)
    idx = np.concatenate(chosen) if chosen else np.empty((0,), dtype=np.int64)
    if idx.shape[0] != int(N):
        idx = sc.fill_to_n_from_pool(idx, np.arange(M, dtype=np.int64), int(N), rng, replace_if_needed=True)
    idx = sc.shuffle_indices(idx, rng)
    return points[idx].astype(np.float32, copy=False), labels[idx].astype(np.int32, copy=False)


def sample_cloud(points, labels, N, method, cap_bg_frac, bg_id, rng, kw, mix):
    if method == "mixed_points":
        return sample_mixed_points(points, labels, N, mix, cap_bg_frac, bg_id, rng, kw)
    return sc.sample_points_labels_by_method(points=points, labels=labels, N=int(N), method=str(method),
                                             cap_bg_frac=cap_bg_frac, bg_id=int(bg_id), rng=rng, **kw)


# ======================================================================================
# Originales y aumentación (mismas semillas y mismo orden que el core)
# ======================================================================================
def _cache_paths(cache_dir, split, stage, i):
    return sc.resume_sample_paths(cache_dir=cache_dir, split_name=split, stage_name=stage, sample_idx=int(i))


def one_original(Xrow, Yrow, split_name, i, N, method, cap_bg_frac, bg_id, seed, kw, mix):
    rng = sc.np_rng(int(seed) + 100000 * sc.split_seed_offset(split_name) + int(i))
    pts = sc.sanitize_points(Xrow)
    lab = sc.sanitize_labels(Yrow, pts.shape[0])
    return sample_cloud(pts, lab, N, method, cap_bg_frac, bg_id, rng, kw, mix)


def one_augmented(Xrow, Yrow, aug_id, i, N, method, cap_bg_frac, bg_id, seed, kw, mix, aug_kw):
    rng = sc.np_rng(int(seed) + 900000 + int(aug_id) * 100000 + int(i))
    pts = sc.sanitize_points(Xrow)
    lab = sc.sanitize_labels(Yrow, pts.shape[0])
    p2, l2 = sc.augment_points_labels(points=pts, labels=lab, rng=rng, **aug_kw)
    return sample_cloud(p2, l2, N, method, cap_bg_frac, bg_id, rng, kw, mix)


def process_originals(X, Y, split_name, N, method, mix, cap_bg_frac, bg_id, seed, kw, cache_dir, overwrite):
    methods = methods_for_block(method, X.shape[0], mix, seed, split_name, 0)
    outX, outY = [], []
    if cache_dir is not None:
        sc.ensure_dir(Path(cache_dir) / split_name / "original")
    for i in sc.iter_progress(range(X.shape[0]), desc=f"Procesando {split_name} ({method})"):
        paths = _cache_paths(cache_dir, split_name, "original", i) if cache_dir is not None else None
        if paths is not None and (not overwrite) and sc.is_valid_cached_sample(paths["x"], paths["y"], paths["done"], N=N):
            xs, ys = sc.load_cached_sample(paths["x"], paths["y"])
        else:
            xs, ys = one_original(X[i], Y[i], split_name, i, N, methods[i], cap_bg_frac, bg_id, seed, kw, mix)
            if paths is not None:
                sc.save_cached_sample(paths["x"], paths["y"], paths["done"], xs, ys,
                                      {"split": split_name, "stage": "original", "sample_idx": int(i), "method": methods[i],
                                       "N": int(N), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        outX.append(xs); outY.append(ys)
    return (np.stack(outX).astype(np.float32, copy=False), np.stack(outY).astype(np.int32, copy=False), methods)


def augment_train(X_full, Y_full, K, N, method, mix, cap_bg_frac, bg_id, seed, kw, aug_kw, cache_dir, overwrite):
    """Bloques aug 1..K, cada uno con TODAS las filas de train (ids originales, antes de cobertura)."""
    n = X_full.shape[0]
    outX, outY, methods = [], [], []
    per_block = {a: methods_for_block(method, n, mix, seed, "train", a) for a in range(1, K + 1)}
    for t in sc.iter_progress(range(n * K), desc=f"AUG train ({method})"):
        aug_id = t // n + 1
        i = t % n
        m = per_block[aug_id][i]
        stage = f"augmentation_aug{aug_id:03d}"
        paths = _cache_paths(cache_dir, "train", stage, i) if cache_dir is not None else None
        if paths is not None and (not overwrite) and sc.is_valid_cached_sample(paths["x"], paths["y"], paths["done"], N=N):
            xs, ys = sc.load_cached_sample(paths["x"], paths["y"])
        else:
            xs, ys = one_augmented(X_full[i], Y_full[i], aug_id, i, N, m, cap_bg_frac, bg_id, seed, kw, mix, aug_kw)
            if paths is not None:
                sc.save_cached_sample(paths["x"], paths["y"], paths["done"], xs, ys,
                                      {"split": "train", "stage": stage, "sample_idx": int(i), "aug_id": int(aug_id),
                                       "method": m, "N": int(N), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        outX.append(xs); outY.append(ys); methods.append(m)
    return np.stack(outX).astype(np.float32, copy=False), np.stack(outY).astype(np.int32, copy=False), methods


# ======================================================================================
# Cobertura con seguimiento (misma lógica de selección que sc.ensure_coverage_min_moves)
# ======================================================================================
def ensure_coverage_tracked(splits: Dict[str, Tuple[np.ndarray, np.ndarray]], rng: np.random.Generator,
                            train_ids: List[int]):
    """
    splits: dict de originales muestreados (train/val/test). Mueve desde train hacia val/test las muestras
    mínimas para que cada clase global aparezca en val y test. Devuelve (moves, moved) con
    moved = [(target, id_train_original), ...] y actualiza train_ids en sitio.
    """
    global_classes = np.unique(np.concatenate([np.unique(splits[s][1]) for s in SPLITS]))
    moves = {"val": 0, "test": 0}
    moved: List[Tuple[str, int]] = []
    for target in ("val", "test"):
        Xt, Yt = splits[target]
        present = set(np.unique(Yt).astype(int).tolist())
        missing = [int(c) for c in global_classes if int(c) not in present]
        for cls in missing:
            Xd, Yd = splits["train"]
            cand = np.where(np.any(Yd == int(cls), axis=1))[0]
            if cand.size == 0:
                continue
            pick = int(rng.choice(cand))
            Xt = np.concatenate([Xt, Xd[pick:pick + 1]], axis=0)
            Yt = np.concatenate([Yt, Yd[pick:pick + 1]], axis=0)
            splits["train"] = (np.delete(Xd, pick, axis=0), np.delete(Yd, pick, axis=0))
            splits[target] = (Xt, Yt)
            moved.append((target, int(train_ids.pop(pick))))
            moves[target] += 1
    return moves, moved


# ======================================================================================
# Cache: huella de configuración
# ======================================================================================
def config_fingerprint(args, merged_rows: Dict[str, List[Dict[str, str]]], shapes: Dict[str, Tuple[int, ...]], X_head: np.ndarray) -> Dict[str, Any]:
    keys = ["N", "sampling_method", "eval_sampling_method", "mix_spec", "cap_bg", "bg_id", "seed", "fps_pool_multiplier",
            "curvature_ratio", "curvature_k", "curvature_max_candidates", "curvature_temperature",
            "curvature_deterministic_top", "boundary_ratio", "boundary_k", "boundary_max_candidates",
            "boundary_fill_method", "use_augmentation", "augment_times", "rotate_deg", "jitter_sigma", "jitter_clip",
            "scale_min", "scale_max", "dropout_rate"]
    cfg = {k: getattr(args, k, None) for k in keys}
    cfg["shapes"] = {k: list(v) for k, v in shapes.items()}
    cfg["merged_fp"] = {k: dt.fingerprint(v) if v else "" for k, v in merged_rows.items()}
    cfg["x_head_md5"] = hashlib.md5(np.ascontiguousarray(X_head).tobytes()).hexdigest()
    return cfg


def check_or_write_cache_config(cache_dir: Path, cfg: Dict[str, Any], overwrite: bool) -> None:
    p = Path(cache_dir) / "config.json"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if p.exists() and not overwrite:
        old = json.loads(p.read_text(encoding="utf-8"))
        if old != json.loads(json.dumps(cfg, default=str)):
            diff = [k for k in sorted(set(old) | set(cfg)) if old.get(k) != json.loads(json.dumps(cfg, default=str)).get(k)]
            raise SystemExit(
                f"[RESUME] El cache {cache_dir} se creó con otra configuración (difieren: {diff}).\n"
                "         Use --overwrite_resume_cache para recalcular o apunte --resume_cache_dir a otra carpeta.")
    sc.atomic_json_dump(json.loads(json.dumps(cfg, default=str)), p)


# ======================================================================================
# Pipeline
# ======================================================================================
def synth_rows(split: str, n: int) -> List[Dict[str, str]]:
    return [{"row_i": str(i), "sample_name": f"{split}_{i:04d}", "patient_id": f"{split}_{i:04d}", "jaw": "", "path": ""}
            for i in range(n)]


def clean_row(r: Dict[str, str]) -> Dict[str, str]:
    r = dict(r)
    if "idx" in r:
        r["merged_idx"] = r.pop("idx")
    if "n_points" in r:
        r["n_points_src"] = r.pop("n_points")
    r.pop("row_i", None)
    return r


def build(args) -> Dict[str, Any]:
    t0 = time.time()
    dataset_dir = Path(args.dataset_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    sc.ensure_dir(out_dir); sc.ensure_dir(out_dir / "artifacts")

    method = str(args.sampling_method).lower()
    eval_method = str(args.eval_sampling_method or method).lower()
    mix = parse_mix_spec(args.mix_spec) if (method in MIXED_METHODS or eval_method in MIXED_METHODS) else None
    cap_bg_frac = sc.resolve_cap_bg_frac(args.cap_bg, int(args.N))
    N = int(args.N)
    K = int(args.augment_times) if (bool(args.use_augmentation) and int(args.augment_times) > 0) else 0
    kw = kw_of(args)
    aug_kw = dict(rotate_deg=float(args.rotate_deg), jitter_sigma=float(args.jitter_sigma), jitter_clip=float(args.jitter_clip),
                  scale_min=float(args.scale_min), scale_max=float(args.scale_max), dropout_rate=float(args.dropout_rate))

    print("=" * 80); print("[START] 03_build_fixed_split.py"); print("=" * 80)
    print(f"[INFO] dataset_dir={dataset_dir}\n[INFO] out_dir={out_dir}\n[INFO] N={N} method={method} eval_method={eval_method} mix={mix}")
    print(f"[INFO] cap_bg_frac={cap_bg_frac} seed={args.seed} aug_times={K}")

    # ---- carga + index del merged (estricto)
    raw = sc.load_merged_dataset(dataset_dir)
    merged_rows: Dict[str, List[Dict[str, str]]] = {}
    for s in SPLITS:
        n = raw[s][0].shape[0]
        if (dataset_dir / f"index_{s}.csv").exists():
            try:
                merged_rows[s] = dt.load_index_strict(dataset_dir, s, n)
            except dt.TraceabilityError as e:
                if not args.allow_no_index:
                    raise SystemExit(f"[TRAZABILIDAD] {e}\n  (regenere el merged con 02_build_merged.py, o agregue row_i con "
                                     "04_attach_index_to_existing_fixed_split.py, o use --allow_no_index)")
                print(f"[WARN] index inválido en {s}: se usan nombres sintéticos ({str(e)[:90]}...)")
                merged_rows[s] = synth_rows(s, n)
        else:
            if not args.allow_no_index:
                raise SystemExit(f"[TRAZABILIDAD] falta {dataset_dir / f'index_{s}.csv'}. Use 02_build_merged.py o --allow_no_index.")
            print(f"[WARN] sin index en {s}: nombres sintéticos")
            merged_rows[s] = synth_rows(s, n)

    id2idx, idx2id, source_label_map = sc.build_or_reuse_label_map(raw, dataset_dir)
    splits_full = sc.remap_all_splits(raw, id2idx)
    del raw; gc.collect()

    # ---- cache seguro
    resume_dir = None
    if bool(args.use_safe_resume):
        resume_dir = sc.resolve_resume_cache_dir(args, out_dir)
        cfg = config_fingerprint(args, merged_rows, {s: splits_full[s][0].shape for s in SPLITS},
                                 splits_full["train"][0][0, :512])
        check_or_write_cache_config(resume_dir, cfg, bool(args.overwrite_resume_cache))
        print(f"[RESUME] cache: {resume_dir}")
    overwrite = bool(args.overwrite_resume_cache)

    # ---- originales
    processed: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    used_methods: Dict[str, List[str]] = {}
    for s in SPLITS:
        m_s = method if s == "train" else eval_method
        Xs, Ys, ms = process_originals(splits_full[s][0], splits_full[s][1], s, N, m_s, mix, cap_bg_frac, args.bg_id,
                                       args.seed, kw, resume_dir, overwrite)
        processed[s] = (Xs, Ys); used_methods[s] = ms
        print(f"[PROC] {s}: X={Xs.shape} bg={sc.compute_bg_fraction(Ys, bg_id=int(args.bg_id)):.4f}")

    # ---- cobertura ANTES de aumentar (solo originales)
    n_full_train = splits_full["train"][0].shape[0]
    train_ids = list(range(n_full_train))
    coverage_moves, moved = {"val": 0, "test": 0}, []
    if bool(args.ensure_coverage):
        coverage_moves, moved = ensure_coverage_tracked(processed, sc.np_rng(int(args.seed) + 777), train_ids)
        print(f"[COVER] movimientos: {coverage_moves} -> {moved}")
    else:
        print("[COVER] desactivado")
    keep = np.array(train_ids, dtype=np.int64)
    m_train_orig = [used_methods["train"][i] for i in keep]
    m_moved = [(t, i, used_methods["train"][i]) for t, i in moved]
    # los moved quedan al final de val/test con el método con el que se muestrearon (el de train)
    for t, _, mm in m_moved:
        used_methods[t].append(mm)

    # ---- aumentación (sobre TODAS las filas de train; luego se descartan las de muestras movidas)
    aug_methods: List[str] = []
    if K > 0:
        Xa, Ya, am = augment_train(splits_full["train"][0], splits_full["train"][1], K, N, method, mix, cap_bg_frac,
                                   args.bg_id, args.seed, kw, aug_kw, resume_dir, overwrite)
        sel = np.array([a * n_full_train + int(i) for a in range(K) for i in keep], dtype=np.int64)
        Xa, Ya = Xa[sel], Ya[sel]
        aug_methods = [am[int(j)] for j in sel]
        Xtr = np.concatenate([processed["train"][0], Xa], axis=0).astype(np.float32, copy=False)
        Ytr = np.concatenate([processed["train"][1], Ya], axis=0).astype(np.int32, copy=False)
        processed["train"] = (Xtr, Ytr)
        print(f"[AUG] train: +{Xa.shape[0]} (K={K}) -> X={Xtr.shape}")
        del Xa, Ya; gc.collect()
    else:
        print("[AUG] desactivado")

    # ---- index (nace aquí)
    base_train = []
    for i in keep:
        r = clean_row(merged_rows["train"][int(i)])
        r["source_split"] = "train"; r["source_row"] = str(int(i))
        base_train.append(r)
    train_rows = dt.expand_train_index(base_train, K, "train")
    for j, r in enumerate(train_rows):
        r["sampling_method"] = m_train_orig[j] if j < len(base_train) else aug_methods[j - len(base_train)]
    index_rows = {"train": train_rows}
    for s in ("val", "test"):
        base = []
        for k, r0 in enumerate(merged_rows[s]):
            r = clean_row(r0); r["source_split"] = s; r["source_row"] = str(k); base.append(r)
        for (t, i, _) in m_moved:
            if t == s:
                r = clean_row(merged_rows["train"][i]); r["source_split"] = "train"; r["source_row"] = str(i); base.append(r)
        rows = dt.eval_index(base, s)
        for j, r in enumerate(rows):
            r["sampling_method"] = used_methods[s][j]
        index_rows[s] = rows
    for s in SPLITS:
        dt.validate_index(index_rows[s], processed[s][0].shape[0], s, "03_build_fixed_split")

    # ---- verificaciones previas a guardar
    report: Dict[str, Any] = {"coverage_moves": coverage_moves, "moved": moved}
    report["recompute"] = verify_recompute(args, index_rows, processed, splits_full, K, N, mix, cap_bg_frac, kw, aug_kw,
                                           method, eval_method, aug_methods_by_row=None)
    aug_ids = [int(r["aug_id"]) for r in index_rows["train"]]
    report["alignment"] = da.audit_alignment(processed["train"][0], processed["train"][1], aug_ids,
                                             max_rows_per_group=int(args.check_rows), drop_tol=0.10, seed=int(args.seed))
    print(f"[AUDIT] coherencia punto-etiqueta: {report['alignment']['groups']} -> {report['alignment']['verdict']}")
    if report["alignment"]["verdict"] == "FAIL":
        raise SystemExit("[AUDIT] Las muestras aumentadas tienen etiquetas desalineadas respecto de sus puntos. No se guarda.")
    report["leak"] = dt.check_no_patient_leak(index_rows)
    if any(v > 0 for v in report["leak"].values()):
        print(f"[WARN] pacientes compartidos entre splits: {report['leak']}")
    del splits_full; gc.collect()

    # ---- pesos, EDA, guardado
    class_weights, class_hist = sc.compute_class_weights_from_train(processed["train"][1], num_classes=int(len(id2idx)))
    for s in SPLITS:
        e = sc.split_eda(processed[s][1], bg_id=int(args.bg_id))
        print(f"  {s}: min={e['min']} max={e['max']} unique={e['unique']} bg={e['bg_frac']*100:.2f}%")
    sc.save_split_arrays(out_dir, processed, compressed=not bool(args.save_uncompressed))
    first = tuple(dt.FIRST_COLS) + ("sampling_method",)
    for s in SPLITS:
        dt.write_index(dt.index_path(out_dir, s), index_rows[s], first)
    sc.save_artifacts(out_dir=out_dir, args=args, id2idx=id2idx, idx2id=idx2id, source_label_map=source_label_map,
                      splits=processed, class_weights=class_weights, class_hist=class_hist,
                      coverage_moves=coverage_moves, elapsed_sec=float(time.time() - t0))
    patch_meta(out_dir, args, method, eval_method, mix, K, index_rows, report)
    sc.json_dump(report, out_dir / "artifacts" / "audit_build.json")
    return {"out_dir": out_dir, "processed": processed, "index_rows": index_rows, "report": report, "K": K}


def verify_recompute(args, index_rows, processed, splits_full, K, N, mix, cap_bg_frac, kw, aug_kw, method, eval_method,
                     aug_methods_by_row=None) -> Dict[str, Any]:
    """Recalcula k filas al azar desde el merged (sin cache) y exige igualdad exacta con lo ensamblado."""
    k = int(args.verify_recompute)
    out = {"requested": k, "checked": 0, "mismatch": []}
    if k <= 0:
        return out
    rng = np.random.default_rng(int(args.seed) + 4242)
    rows = index_rows["train"]
    n_orig = sum(1 for r in rows if r["aug_id"] == "0")
    pick = []
    if n_orig:
        pick += [int(x) for x in rng.choice(n_orig, size=min(k, n_orig), replace=False)]
    if K > 0:
        n_aug = len(rows) - n_orig
        pick += [n_orig + int(x) for x in rng.choice(n_aug, size=min(k, n_aug), replace=False)]
    Xtr, Ytr = processed["train"]
    for j in pick:
        r = rows[j]; src = int(r["source_row"]); a = int(r["aug_id"]); m = r["sampling_method"]
        if a == 0:
            xs, ys = one_original(splits_full["train"][0][src], splits_full["train"][1][src], "train", src, N, m,
                                  cap_bg_frac, args.bg_id, args.seed, kw, mix)
        else:
            xs, ys = one_augmented(splits_full["train"][0][src], splits_full["train"][1][src], a, src, N, m,
                                   cap_bg_frac, args.bg_id, args.seed, kw, mix, aug_kw)
        ok = np.array_equal(xs, Xtr[j]) and np.array_equal(ys, Ytr[j])
        out["checked"] += 1
        if not ok:
            out["mismatch"].append({"row_i": j, "sample_name": r["sample_name"], "aug_id": a})
    print(f"[VERIFY] recomputo exacto: {out['checked']} filas, discrepancias={len(out['mismatch'])}")
    if out["mismatch"]:
        raise SystemExit(f"[VERIFY] Filas que NO coinciden con su recomputo: {out['mismatch']}. "
                         "Probable cache viejo o desorden del index. Use --overwrite_resume_cache.")
    return out


def patch_meta(out_dir, args, method, eval_method, mix, K, index_rows, report):
    p = Path(out_dir) / "artifacts" / "meta.json"
    meta = json.loads(p.read_text(encoding="utf-8"))
    meta["script_name"] = "03_build_fixed_split.py (core: sampling_core_v3safe.py)"
    meta["sampling_method"] = method
    meta["eval_sampling_method"] = eval_method
    meta["mix_spec"] = None if mix is None else [[m, f] for m, f in mix]
    meta["coverage_before_augmentation"] = True
    meta["index"] = {s: {"rows": len(index_rows[s]), "fingerprint": dt.fingerprint(index_rows[s])} for s in SPLITS}
    meta["alignment_audit"] = report["alignment"]
    meta["traceability_note"] = ("index_{train,val,test}.csv escritos por este script (columna row_i obligatoria). "
                                 "Orden de train: originales, luego aug 1, aug 2, ...")
    p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (Path(out_dir) / "meta_sampling.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


# ======================================================================================
# CLI
# ======================================================================================
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Etapa 3 definitiva: fixed_split alineado con index y muestreo mixto.")
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--N", type=int, default=8192)
    ap.add_argument("--sampling_method", type=str, default="random", choices=list(PURE_METHODS) + list(MIXED_METHODS))
    ap.add_argument("--eval_sampling_method", type=str, default=None, choices=list(PURE_METHODS) + list(MIXED_METHODS),
                    help="método para val/test (default: el mismo de train)")
    ap.add_argument("--mix_spec", type=str, default=None, help="ej: 'fps:0.6,boundary_labels:0.4'")
    ap.add_argument("--cap_bg", type=float, default=None)
    ap.add_argument("--bg_id", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fps_pool_multiplier", type=float, default=4.0)
    ap.add_argument("--curvature_ratio", type=float, default=0.35)
    ap.add_argument("--curvature_k", type=int, default=16)
    ap.add_argument("--curvature_max_candidates", type=int, default=50000)
    ap.add_argument("--curvature_temperature", type=float, default=0.35)
    ap.add_argument("--curvature_deterministic_top", action="store_true")
    ap.add_argument("--boundary_ratio", type=float, default=0.45)
    ap.add_argument("--boundary_k", type=int, default=16)
    ap.add_argument("--boundary_max_candidates", type=int, default=60000)
    ap.add_argument("--boundary_fill_method", type=str, default="fps", choices=["fps", "random"])
    ap.add_argument("--use_augmentation", action="store_true")
    ap.add_argument("--augment_times", type=int, default=2)
    ap.add_argument("--rotate_deg", type=float, default=15.0)
    ap.add_argument("--jitter_sigma", type=float, default=0.005)
    ap.add_argument("--jitter_clip", type=float, default=0.02)
    ap.add_argument("--scale_min", type=float, default=0.95)
    ap.add_argument("--scale_max", type=float, default=1.05)
    ap.add_argument("--dropout_rate", type=float, default=0.05)
    ap.add_argument("--ensure_coverage", action="store_true")
    ap.add_argument("--copy_label_map_from_source", action="store_true")
    ap.add_argument("--save_uncompressed", action="store_true")
    ap.add_argument("--use_safe_resume", action="store_true")
    ap.add_argument("--resume_cache_dir", type=str, default=None)
    ap.add_argument("--overwrite_resume_cache", action="store_true")
    ap.add_argument("--cleanup_resume_cache", action="store_true")
    # nuevos
    ap.add_argument("--allow_no_index", action="store_true", help="permite construir sin index del merged (nombres sintéticos)")
    ap.add_argument("--check_rows", type=int, default=64, help="filas por grupo para la auditoría de coherencia")
    ap.add_argument("--verify_recompute", type=int, default=2, help="filas (originales y aumentadas) a recomputar y comparar")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if int(args.N) <= 0 or int(args.seed) < 0 or int(args.bg_id) < 0:
        raise ValueError("--N > 0, --seed >= 0, --bg_id >= 0")
    if not (0 <= float(args.curvature_ratio) <= 1 and 0 <= float(args.boundary_ratio) <= 1):
        raise ValueError("--curvature_ratio y --boundary_ratio deben estar en [0,1]")
    if not Path(args.dataset_dir).exists():
        raise FileNotFoundError(args.dataset_dir)
    res = build(args)
    out_dir = Path(args.out_dir).resolve()
    print("\n[POST-SAVE VALIDATION]")
    saved = {s: (sc.load_npz_array(out_dir / f"X_{s}.npz", "X"), sc.load_npz_array(out_dir / f"Y_{s}.npz", "Y")) for s in SPLITS}
    sc.validate_dataset_shapes(saved, expected_N=int(args.N))
    sc.validate_class_presence(saved)
    sc.validate_bg_cap(saved, cap_bg_frac=sc.resolve_cap_bg_frac(args.cap_bg, int(args.N)), bg_id=int(args.bg_id))
    sc.validate_sampling_distribution(saved, bg_id=int(args.bg_id))
    for s in SPLITS:
        dt.load_index_strict(out_dir, s, saved[s][0].shape[0])
    if bool(args.cleanup_resume_cache) and bool(args.use_safe_resume):
        shutil.rmtree(sc.resolve_resume_cache_dir(args, out_dir), ignore_errors=True)
        print("[RESUME] cache eliminado (--cleanup_resume_cache)")
    print(f"\n[SUCCESS] {out_dir}\n  index_*.csv escritos y validados (row_i 0..n-1). Nada más que ejecutar para trazabilidad.")


if __name__ == "__main__":
    main()
