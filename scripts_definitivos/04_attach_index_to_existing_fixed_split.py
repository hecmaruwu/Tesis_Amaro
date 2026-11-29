#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_attach_index_to_existing_fixed_split.py

Para fixed_split YA construidos (sin index, o con el index del merged antiguo). Reemplaza a
create_traceability_indices_for_fixed_split.py y agrega dos cosas:

  * el index que escribe SIEMPRE tiene `row_i` 0..n-1 (valida contra el tamaño de X_*.npz);
    el index del merged puede ser el antiguo (columna `idx` global, sin row_i): se usa solo su ORDEN.
  * AUDITORÍA DE ALINEACIÓN: compara la coherencia punto-etiqueta de las filas originales vs las
    aumentadas. Imprime ALINEADO / DESALINEADO. Un fixed_split construido con
    augmentation_and_split_paperlike_v3.py (sin _SAFE_RESUME) sale DESALINEADO en las filas aumentadas.

Uso:
  python 04_attach_index_to_existing_fixed_split.py --source_dir merged_200k --target_dir fixed_split/8192/xxx \
         --augment_times 2 --overwrite
  python 04_attach_index_to_existing_fixed_split.py --target_dir fixed_split/8192/xxx --augment_times 2 --audit_only
"""
import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dental_trace as dt  # noqa: E402
import dental_audit as da  # noqa: E402

SPLITS = ("train", "val", "test")


def npz_arr(path, key):
    with np.load(path) as d:
        return d[key]


def backup(path: Path):
    if path.exists():
        bkp = path.with_suffix(path.suffix + f".bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        shutil.copy2(path, bkp)
        print(f"[BACKUP] {path.name} -> {bkp.name}")


def build_rows(source_dir: Path, lens: dict, augment_times):
    base = {}
    for s in SPLITS:
        rows = dt.read_index(dt.index_path(source_dir, s))
        if not rows or "sample_name" not in rows[0]:
            raise dt.TraceabilityError(f"{dt.index_path(source_dir, s)}: sin columna sample_name")
        for i, r in enumerate(rows):
            if "idx" in r:
                r["merged_idx"] = r.pop("idx")
            r["row_i"] = str(i)                        # solo se usa el ORDEN del index del merged
            r.setdefault("patient_id", r["sample_name"])
        base[s] = rows
    n_tr = len(base["train"])
    if augment_times is None:
        if lens["train"] % n_tr:
            raise ValueError(f"No puedo inferir augment_times (train={lens['train']}, index={n_tr})")
        augment_times = lens["train"] // n_tr - 1
    if n_tr * (1 + int(augment_times)) != lens["train"]:
        raise ValueError(f"No calza train: index={n_tr} x (1+{augment_times}) != {lens['train']}")
    out = {"train": dt.expand_train_index(base["train"], int(augment_times), "train")}
    for s in ("val", "test"):
        if len(base[s]) != lens[s]:
            raise ValueError(f"No calza {s}: index={len(base[s])} != X={lens[s]} (cambió el split o el orden)")
        out[s] = dt.eval_index(base[s], s)
    for s in SPLITS:                                    # alias compatibles con create_traceability antiguo
        for r in out[s]:
            r["trace_split"] = r["source_split"]; r["trace_row_in_source_split"] = r["source_row"]
    return out, int(augment_times)


def audit_dir(target_dir: Path, augment_times: int, check_rows: int = 64):
    X = npz_arr(target_dir / "X_train.npz", "X"); Y = npz_arr(target_dir / "Y_train.npz", "Y")
    n0 = X.shape[0] // (1 + augment_times)
    aug_ids = [i // n0 for i in range(X.shape[0])]
    rep = da.audit_alignment(X, Y, aug_ids, max_rows_per_group=check_rows)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_dir", default=None, help="merged_* con index (antiguo o nuevo)")
    ap.add_argument("--target_dir", required=True)
    ap.add_argument("--augment_times", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--audit_only", action="store_true")
    ap.add_argument("--check_rows", type=int, default=64)
    a = ap.parse_args(argv)
    target = Path(a.target_dir).resolve()
    lens = {}
    for s in SPLITS:
        lens[s] = npz_arr(target / f"X_{s}.npz", "X").shape[0]
        if npz_arr(target / f"Y_{s}.npz", "Y").shape[0] != lens[s]:
            raise ValueError(f"{s}: X e Y con distinto número de muestras")
    print("[TARGET]", lens)
    aug = a.augment_times
    if not a.audit_only:
        if not a.source_dir:
            raise SystemExit("--source_dir es obligatorio salvo con --audit_only")
        rows, aug = build_rows(Path(a.source_dir).resolve(), lens, a.augment_times)
        for s in SPLITS:
            p = dt.index_path(target, s)
            if p.exists() and not a.overwrite:
                raise SystemExit(f"Ya existe {p}. Use --overwrite (se deja copia .bak).")
            backup(p)
            dt.write_index(p, rows[s], tuple(dt.FIRST_COLS))
            dt.validate_index(dt.read_index(p), lens[s], s, str(p))
        print(f"[OK] index escritos y validados (augment_times={aug})")
    if aug is None:
        aug = 0
    rep = audit_dir(target, int(aug), a.check_rows)
    print("[AUDIT] coherencia punto-etiqueta por bloque (0=originales):", {k: round(v["mean"], 3) for k, v in rep["groups"].items()})
    if rep["verdict"] == "OK":
        print("[AUDIT] ALINEADO: las muestras aumentadas conservan sus etiquetas.")
    elif rep["verdict"] == "FAIL":
        print("[AUDIT] DESALINEADO: las filas aumentadas (bloques %s) NO calzan con sus etiquetas.\n"
              "        Es el defecto de augmentation_and_split_paperlike_v3.py. Reconstruya con 03_build_fixed_split.py." % rep["bad_groups"])
    else:
        print("[AUDIT] sin aumentadas que comparar (n/a).")
    (target / "artifacts").mkdir(exist_ok=True)
    (target / "artifacts" / "audit_alignment.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print(f"\n[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
