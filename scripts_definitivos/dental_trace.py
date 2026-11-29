#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dental_trace.py  (numpy/csv puro, sin torch)

Trazabilidad de punta a punta del pipeline definitivo.

Regla única: cada dataset (merged_* o fixed_split) guarda junto a X_*.npz / Y_*.npz tres archivos
  index_train.csv, index_val.csv, index_test.csv
con UNA fila por muestra del .npz, en el MISMO orden, y con una columna `row_i` explícita
(0..n-1 dentro del split). Esa columna es lo que usan entrenamiento e inferencia; nunca se usa
una columna global (`idx`) como número de fila.

Columnas:
  row_i        fila dentro del split (obligatoria, debe ser 0..n-1 en orden)
  sample_name  identificador del caso (carpeta del paciente/arcada)
  patient_id   paciente (por defecto igual a sample_name)
  jaw, path    arcada y carpeta de origen
  base_row     (fixed_split) fila de la muestra original de la que viene
  aug_id       (fixed_split) 0 = original, 1..K = copia aumentada
  augmented    (fixed_split) 0/1
  source_split / source_row  (fixed_split) split y fila en el merged de origen

Nada de aquí busca archivos en carpetas vecinas: si el index no está en el dataset, falla.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence

SPLITS = ("train", "val", "test")
REQUIRED_COLS = ("row_i", "sample_name")


class TraceabilityError(RuntimeError):
    pass


def index_path(data_dir, split: str) -> Path:
    return Path(data_dir) / f"index_{split}.csv"


def write_index(path, rows: List[Dict], first_cols: Sequence[str] = ()) -> List[str]:
    """Escribe rows (lista de dicts). Devuelve el orden de columnas usado."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for c in list(first_cols):
        if c not in fields:
            fields.append(c)
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    return fields


def read_index(path) -> List[Dict[str, str]]:
    path = Path(path)
    if not path.exists():
        raise TraceabilityError(f"No existe el index: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames is None:
            raise TraceabilityError(f"Index vacío: {path}")
        keep = [c for c in rd.fieldnames if c and not c.startswith("Unnamed")]
        rows = [{k: r.get(k, "") for k in keep} for r in rd]
    return rows


def validate_index(rows: List[Dict[str, str]], n_expected: Optional[int], split: str,
                   where: str = "") -> None:
    """row_i debe existir y ser exactamente 0..n-1; el largo debe calzar con el .npz."""
    tag = f"{split} ({where})" if where else split
    if not rows:
        raise TraceabilityError(f"{tag}: index vacío")
    cols = set(rows[0].keys())
    miss = [c for c in REQUIRED_COLS if c not in cols]
    if miss:
        raise TraceabilityError(
            f"{tag}: faltan columnas {miss}. Columnas presentes: {sorted(cols)}. "
            "Un index con `idx` global (merged antiguo) NO sirve como index de filas: "
            "hay que regenerarlo con 02_build_merged.py / 03_build_fixed_split.py "
            "o con 04_attach_index_to_existing_fixed_split.py.")
    try:
        got = [int(r["row_i"]) for r in rows]
    except Exception as e:  # noqa: BLE001
        raise TraceabilityError(f"{tag}: row_i no es entero ({e})")
    if got != list(range(len(rows))):
        raise TraceabilityError(f"{tag}: row_i debe ser 0..{len(rows)-1} en orden (primeros: {got[:8]})")
    if n_expected is not None and len(rows) != int(n_expected):
        raise TraceabilityError(
            f"{tag}: el index tiene {len(rows)} filas pero el .npz tiene {n_expected} muestras")
    empty = [r["row_i"] for r in rows if not str(r.get("sample_name", "")).strip()]
    if empty:
        raise TraceabilityError(f"{tag}: sample_name vacío en filas {empty[:8]}")


def load_index_strict(data_dir, split: str, n_expected: int) -> List[Dict[str, str]]:
    p = index_path(data_dir, split)
    if not p.exists():
        raise TraceabilityError(
            f"Falta {p}.\n"
            "  - Si el dataset se construyó con 03_build_fixed_split.py ya debería existir.\n"
            "  - Si es un fixed_split antiguo: python 04_attach_index_to_existing_fixed_split.py "
            "--source_dir <carpeta con index del merged> --target_dir <este dataset>.\n"
            "  - Para entrenar igual sin nombres: --allow_no_index (no recomendado).")
    rows = read_index(p)
    validate_index(rows, n_expected, split, where=str(p))
    return rows


def index_map(rows: Optional[List[Dict[str, str]]]) -> Dict[int, Dict[str, str]]:
    """row_i -> fila. None -> {}."""
    if not rows:
        return {}
    return {int(r["row_i"]): r for r in rows}


def fingerprint(rows: List[Dict[str, str]]) -> str:
    h = hashlib.md5()
    for r in rows:
        h.update((str(r.get("sample_name", "")) + "|" + str(r.get("aug_id", "0")) + "\n").encode())
    return h.hexdigest()


def patient_key(r: Dict[str, str]) -> str:
    return str(r.get("patient_id") or r.get("sample_name"))


def check_no_patient_leak(index_by_split: Dict[str, List[Dict[str, str]]]) -> Dict[str, int]:
    """Cuenta pacientes (muestras originales, aug_id == 0) compartidos entre splits. Debe ser 0."""
    keys = {}
    for sp, rows in index_by_split.items():
        keys[sp] = {patient_key(r) for r in rows if str(r.get("aug_id", "0")) in ("0", "")}
    out = {}
    names = list(keys)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            out[f"{names[i]}&{names[j]}"] = len(keys[names[i]] & keys[names[j]])
    return out


def expand_train_index(base_rows: List[Dict[str, str]], augment_times: int,
                       source_split: str = "train") -> List[Dict[str, str]]:
    """
    Orden del fixed_split: todos los originales, luego aug 1 completo, luego aug 2 completo, ...
    base_rows: index de los originales YA en el orden final del split (después de mover cobertura).
    """
    out: List[Dict[str, str]] = []
    n = len(base_rows)
    for aug_id in range(1 + int(augment_times)):
        for b, r in enumerate(base_rows):
            nr = dict(r)
            nr["row_i"] = str(aug_id * n + b)
            nr["base_row"] = str(b)
            nr["aug_id"] = str(aug_id)
            nr["augmented"] = "0" if aug_id == 0 else "1"
            nr.setdefault("source_split", source_split)
            nr.setdefault("source_row", str(b))
            out.append(nr)
    return out


def eval_index(base_rows: List[Dict[str, str]], split: str) -> List[Dict[str, str]]:
    out = []
    for i, r in enumerate(base_rows):
        nr = dict(r)
        nr["row_i"] = str(i)
        nr["base_row"] = str(i)
        nr["aug_id"] = "0"
        nr["augmented"] = "0"
        nr.setdefault("source_split", split)
        nr.setdefault("source_row", str(i))
        out.append(nr)
    return out


FIRST_COLS = ("row_i", "sample_name", "patient_id", "jaw", "base_row", "aug_id", "augmented",
              "source_split", "source_row")
