#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_build_merged.py  -- ETAPA 2 definitiva (reemplaza build_merged_pointcloud_dataset.py)

Empaqueta las nubes preprocesadas (processed_struct_safe, 200k pts) en NPZ por split.
Los arreglos X_*.npz / Y_*.npz son IDÉNTICOS bit a bit a los del script original con la misma semilla
(el split es el mismo shuffle). Lo que cambia:

  1) index_{train,val,test}.csv SIEMPRE trae `row_i` (0..n-1, mismo orden que el .npz),
     `sample_name`, `patient_id`, `jaw`, `path`, `n_points`, `has_labels` y `idx` (id global, solo informativo).
     Las etapas siguientes y el entrenamiento usan `row_i`, nunca `idx`.
  2) Etiquetas que no calzan con los puntos => ERROR (antes se rellenaban/truncaban en silencio).
     --on_label_mismatch pad  reproduce el comportamiento antiguo; skip descarta la muestra.
  3) Remapeo de etiquetas con una tabla (searchsorted) en vez de np.vectorize (mismo resultado, mucho más rápido).
  4) Opcional: --patient_regex "^(.*?)_(upper|lower)$" para derivar patient_id, y --split_by_patient para que
     un paciente nunca quede repartido entre splits (solo importa si se usan upper+lower).
  5) Opcional: --expect_classes 15 aborta si el número de clases no es el esperado.

Uso típico de la tesis (solo arcada superior):
  python 02_build_merged.py --in_root processed_struct_safe --out_dir merged_200k --n_points 200000 \
      --jaws upper --seed 42 --ratios 0.8 0.1 0.1 --expect_classes 15
"""
import argparse
import gc
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dental_trace as dt  # noqa: E402


# ------------------------- Utils (idénticas al original) -------------------------
def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def normalize(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        return points.astype(np.float32, copy=False)
    if not np.isfinite(points).all():
        points = np.nan_to_num(points, nan=0.0, posinf=0.0, neginf=0.0)
    points = points - points.mean(axis=0, keepdims=True)
    d = np.linalg.norm(points, axis=1)
    m = float(d.max()) if d.size else 1.0
    if np.isfinite(m) and m > 0:
        points = points / m
    return points


def load_sample(folder: Path, on_mismatch: str = "error") -> Tuple[np.ndarray, np.ndarray]:
    pc_path = folder / "point_cloud.npy"
    if not pc_path.exists():
        raise FileNotFoundError(f"No existe {pc_path}")
    X = np.load(pc_path).astype(np.float32)
    if X.ndim != 2 or X.shape[1] != 3 or X.shape[0] == 0:
        raise ValueError(f"point_cloud.npy inválido en {folder} (shape={getattr(X, 'shape', None)})")
    y_path = folder / "labels.npy"
    if y_path.exists():
        Y = np.load(y_path).astype(np.int32).reshape(-1)
        if Y.shape[0] != X.shape[0]:
            if on_mismatch == "error":
                raise ValueError(f"labels.npy ({Y.shape[0]}) no calza con point_cloud.npy ({X.shape[0]}) en {folder}. "
                                 "Use --on_label_mismatch pad|skip solo si sabe lo que hace.")
            m = min(Y.shape[0], X.shape[0])
            Y = Y[:m]
            if m < X.shape[0]:
                pad_val = int(Y[-1]) if Y.size else 0
                Y = np.pad(Y, (0, X.shape[0] - m), mode="constant", constant_values=pad_val)
    else:
        Y = np.zeros((X.shape[0],), dtype=np.int32)
    return X, Y


def build_label_map(all_labels: np.ndarray):
    unique = sorted(int(x) for x in np.unique(all_labels))
    id2idx = {int(v): i for i, v in enumerate(unique)}
    idx2id = {i: int(v) for i, v in enumerate(unique)}
    return id2idx, idx2id


def remap_labels(Y: np.ndarray, id2idx: Dict[int, int]) -> np.ndarray:
    uniq = np.array(sorted(id2idx.keys()), dtype=np.int64)
    pos = np.searchsorted(uniq, Y.astype(np.int64))
    return pos.astype(np.int32, copy=False)


def split_indices(n: int, ratios=(0.8, 0.1, 0.1), seed: int = 42):
    if n <= 0:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=int)
    seed_all(seed)
    idx = np.arange(n)
    np.random.shuffle(idx)
    r_train, r_val, r_test = ratios
    n_train = int(r_train * n)
    n_val = int(r_val * n)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def split_indices_by_patient(patients: List[str], ratios, seed: int):
    """Mezcla pacientes (no muestras) y reparte; todas las muestras de un paciente caen en el mismo split."""
    uniq = sorted(set(patients))
    seed_all(seed)
    order = np.arange(len(uniq)); np.random.shuffle(order)
    n = len(uniq)
    n_tr = int(ratios[0] * n); n_va = int(ratios[1] * n)
    which = {}
    for k, o in enumerate(order):
        which[uniq[int(o)]] = 0 if k < n_tr else (1 if k < n_tr + n_va else 2)
    parts = ([], [], [])
    for i, p in enumerate(patients):
        parts[which[p]].append(i)
    return tuple(np.array(sorted(p), dtype=int) for p in parts)


def resolve_base_dir(in_root: Path, n_points: int, jaws: List[str]) -> Tuple[Path, bool]:
    cand_a = in_root / str(n_points)
    if cand_a.exists() and all((cand_a / j).exists() for j in jaws):
        return cand_a, True
    if all((in_root / j).exists() for j in jaws):
        return in_root, False
    return cand_a, True


def main(argv: Optional[List[str]] = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_points", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    ap.add_argument("--jaws", type=str, default="upper,lower")
    ap.add_argument("--require_labels", action="store_true")
    ap.add_argument("--on_label_mismatch", choices=["error", "pad", "skip"], default="error")
    ap.add_argument("--patient_regex", type=str, default=None,
                    help="regex con 1 grupo que extrae patient_id desde sample_name (default: patient_id = sample_name)")
    ap.add_argument("--split_by_patient", action="store_true")
    ap.add_argument("--expect_classes", type=int, default=None)
    args = ap.parse_args(argv)

    seed_all(args.seed)
    in_root = Path(args.in_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "artifacts").mkdir(exist_ok=True)
    jaws = [j.strip() for j in args.jaws.split(",") if j.strip()]
    if not jaws:
        raise SystemExit("[ERROR] --jaws vacío. Ej: --jaws upper,lower")
    rx = re.compile(args.patient_regex) if args.patient_regex else None

    base_dir, uses_npoints_subdir = resolve_base_dir(in_root, args.n_points, jaws)
    print("[INFO] in_root:", in_root)
    print("[INFO] base_dir:", base_dir, "(layout A)" if uses_npoints_subdir else "(layout B)")
    print("[INFO] jaws:", jaws, "| ratios:", args.ratios)

    all_X: List[np.ndarray] = []
    all_Y: List[np.ndarray] = []
    meta_rows: List[Dict] = []
    skipped = 0

    for jaw in jaws:
        jaw_dir = base_dir / jaw
        if not jaw_dir.exists():
            print(f"[WARN] No existe jaw_dir: {jaw_dir}")
            continue
        for case_dir in sorted(jaw_dir.iterdir()):
            if not case_dir.is_dir():
                continue
            if not (case_dir / "point_cloud.npy").exists():
                skipped += 1
                continue
            if args.require_labels and not (case_dir / "labels.npy").exists():
                skipped += 1
                continue
            try:
                X, Y = load_sample(case_dir, on_mismatch="pad" if args.on_label_mismatch == "pad" else "error")
            except ValueError as e:
                if args.on_label_mismatch == "skip":
                    print(f"[WARN] descartada {case_dir.name}: {e}")
                    skipped += 1
                    continue
                raise
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] No se pudo leer {case_dir}: {e}")
                skipped += 1
                continue
            X = normalize(X)
            if args.n_points is not None and X.shape[0] != int(args.n_points):
                print(f"[WARN] {jaw}/{case_dir.name}: X tiene {X.shape[0]} pts, esperado {args.n_points}. Igual lo incluyo.")
            pid = case_dir.name
            if rx is not None:
                mm = rx.search(case_dir.name)
                pid = mm.group(1) if mm else case_dir.name
            all_X.append(X.astype(np.float32, copy=False))
            all_Y.append(Y.astype(np.int32, copy=False))
            meta_rows.append({
                "sample_name": case_dir.name, "patient_id": pid, "jaw": jaw, "path": str(case_dir),
                "n_points": int(X.shape[0]), "has_labels": int((case_dir / "labels.npy").exists()),
            })

    if not all_X:
        raise SystemExit(
            "[ERROR] No se encontró ninguna muestra.\n"
            f"  esperado layout A: {in_root / str(args.n_points) / jaws[0] / '<CASE>/point_cloud.npy'}\n"
            f"  esperado layout B: {in_root / jaws[0] / '<CASE>/point_cloud.npy'}\n")
    npts = {x.shape[0] for x in all_X}
    if len(npts) != 1:
        raise SystemExit(f"[ERROR] Hay muestras con distinto número de puntos {sorted(npts)}; no se pueden apilar.")

    X = np.stack(all_X, axis=0).astype(np.float32, copy=False)
    Y = np.stack(all_Y, axis=0).astype(np.int32, copy=False)
    del all_X, all_Y
    gc.collect()
    print(f"[OK] Dataset cargado: {X.shape[0]} muestras | P={X.shape[1]} | skipped={skipped}")

    id2idx, idx2id = build_label_map(Y)
    if args.expect_classes is not None and len(id2idx) != int(args.expect_classes):
        raise SystemExit(f"[ERROR] Se encontraron {len(id2idx)} clases ({sorted(id2idx)}), se esperaban {args.expect_classes}.")
    with (out_dir / "artifacts" / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump({"id2idx": id2idx, "idx2id": idx2id}, f, indent=2)
    Y_remap = remap_labels(Y, id2idx)

    if args.split_by_patient:
        itrain, ival, itest = split_indices_by_patient([r["patient_id"] for r in meta_rows], tuple(args.ratios), args.seed)
    else:
        itrain, ival, itest = split_indices(X.shape[0], ratios=tuple(args.ratios), seed=args.seed)

    index_by_split = {}
    for name, idxs in (("train", itrain), ("val", ival), ("test", itest)):
        np.savez_compressed(out_dir / f"X_{name}.npz", X=X[idxs])
        np.savez_compressed(out_dir / f"Y_{name}.npz", Y=Y_remap[idxs])
        rows = []
        for r_i, g in enumerate(idxs):
            row = {"row_i": r_i, **meta_rows[int(g)], "idx": int(g)}
            rows.append(row)
        if rows:
            dt.validate_index([{k: str(v) for k, v in r.items()} for r in rows], len(idxs), name, "02_build_merged")
        dt.write_index(dt.index_path(out_dir, name), rows, ("row_i", "sample_name", "patient_id", "jaw"))
        index_by_split[name] = rows
        print(f"[SAVE] {name}: {len(idxs)} muestras")

    leak = dt.check_no_patient_leak({k: [{kk: str(vv) for kk, vv in r.items()} for r in v] for k, v in index_by_split.items()})
    if any(v > 0 for v in leak.values()):
        print(f"[WARN] pacientes compartidos entre splits: {leak} (use --split_by_patient si corresponde)")

    meta = {
        "script": "02_build_merged.py", "in_root": str(in_root), "base_dir": str(base_dir),
        "uses_npoints_subdir": bool(uses_npoints_subdir), "n_points_expected": int(args.n_points),
        "n_samples": int(X.shape[0]), "n_points_actual": int(X.shape[1]), "n_classes": int(len(id2idx)),
        "seed": int(args.seed), "ratios": {"train": float(args.ratios[0]), "val": float(args.ratios[1]), "test": float(args.ratios[2])},
        "jaws": list(jaws), "require_labels": bool(args.require_labels), "on_label_mismatch": args.on_label_mismatch,
        "split_by_patient": bool(args.split_by_patient), "patient_leak": leak,
        "labels_unique_original": sorted(int(k) for k in id2idx.keys()),
        "index_has_row_i": True,
    }
    with (out_dir / "artifacts" / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[DONE] {out_dir} | clases originales: {meta['labels_unique_original']}")


if __name__ == "__main__":
    main()
