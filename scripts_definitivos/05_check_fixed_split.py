#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_check_fixed_split.py (sin torch) -- auditoría rápida de un fixed_split ANTES de entrenar.

Comprueba: formas y N, index_*.csv (row_i 0..n-1, largo, nombres), pacientes repetidos entre splits,
clases presentes por split (incluye d21/d11/d22), fracción de fondo, alineación punto-etiqueta de las copias
aumentadas (coherencia), y duplicados exactos de nube entre splits. Escribe artifacts/check_fixed_split.json.
Código de salida 0 = todo OK; 1 = hay al menos un FALLO.

  python 05_check_fixed_split.py --data_dir fixed_split/8192/random_upper_only_seed42_aug2_ALIGNED --d21 8
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dental_audit as da  # noqa: E402
import dental_trace as dt  # noqa: E402

SPLITS = ("train", "val", "test")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--d21", type=int, default=8)
    ap.add_argument("--teeth", type=str, default="d11:1,d21:8,d22:9")
    ap.add_argument("--bg", type=int, default=0)
    ap.add_argument("--check_rows", type=int, default=64)
    a = ap.parse_args(argv)
    d = Path(a.data_dir)
    fails, warns, rep = [], [], {}
    X, Y = {}, {}
    for s in SPLITS:
        with np.load(d / f"X_{s}.npz") as z: X[s] = z["X"]
        with np.load(d / f"Y_{s}.npz") as z: Y[s] = z["Y"]
        if X[s].shape[:2] != Y[s].shape or X[s].shape[2] != 3:
            fails.append(f"{s}: formas X{X[s].shape} Y{Y[s].shape}")
        if not np.isfinite(X[s]).all():
            fails.append(f"{s}: X con NaN/Inf")
    Ns = {X[s].shape[1] for s in SPLITS}
    if len(Ns) != 1: fails.append(f"N distinto entre splits: {Ns}")
    C = int(max(Y[s].max() for s in SPLITS)) + 1
    rep["C"] = C; rep["n"] = {s: int(X[s].shape[0]) for s in SPLITS}; rep["N"] = sorted(int(n) for n in Ns)
    rows = {}
    for s in SPLITS:
        try:
            rows[s] = dt.load_index_strict(d, s, X[s].shape[0])
        except dt.TraceabilityError as e:
            fails.append(f"index {s}: {str(e).splitlines()[0]}")
    if len(rows) == 3:
        leak = dt.check_no_patient_leak(rows); rep["patient_leak"] = leak
        if any(leak.values()): fails.append(f"pacientes compartidos entre splits: {leak}")
        for s in ("val", "test"):
            if any(r.get("aug_id", "0") not in ("0", "") for r in rows[s]): fails.append(f"{s} tiene filas aumentadas")
        tr = rows["train"]
        aug = [int(r.get("aug_id", 0) or 0) for r in tr]
        K = max(aug)
        n0 = sum(1 for v in aug if v == 0)
        if len(tr) != n0 * (K + 1): fails.append(f"train: {len(tr)} filas != {n0} x {K+1}")
        al = da.audit_alignment(X["train"], Y["train"], aug, max_rows_per_group=a.check_rows)
        rep["alignment"] = al
        if al["verdict"] == "FAIL": fails.append(f"copias aumentadas DESALINEADAS (bloques {al['bad_groups']})")
        rep["index_fingerprint"] = {s: dt.fingerprint(rows[s]) for s in SPLITS}
    teeth = [(t.split(":")[0], int(t.split(":")[1])) for t in a.teeth.split(",") if ":" in t]
    rep["classes"] = {}
    for s in SPLITS:
        pres = np.unique(Y[s]); hist = np.bincount(Y[s].ravel(), minlength=C)
        rep["classes"][s] = {"present": int(pres.size), "missing": [int(c) for c in range(C) if c not in set(pres.tolist())],
                             "bg_frac": float((Y[s] == a.bg).mean()),
                             "samples_with_only_bg": int(sum(1 for i in range(Y[s].shape[0]) if np.unique(Y[s][i]).size == 1 and Y[s][i][0] == a.bg))}
        for n, idx in teeth + [("d21", a.d21)]:
            rep["classes"][s][f"n_samples_with_{n}"] = int((Y[s] == idx).any(axis=1).sum())
        if s != "train" and rep["classes"][s]["missing"]:
            warns.append(f"{s}: faltan clases {rep['classes'][s]['missing']}")
        if rep["classes"][s][f"n_samples_with_d21"] == 0: fails.append(f"{s}: ninguna muestra contiene d21")
    h = {s: {hashlib.md5(np.ascontiguousarray(X[s][i]).tobytes()).hexdigest() for i in range(X[s].shape[0])} for s in SPLITS}
    dup = {f"{p}&{q}": len(h[p] & h[q]) for p, q in (("train", "val"), ("train", "test"), ("val", "test"))}
    rep["exact_duplicate_clouds"] = dup
    if any(dup.values()): fails.append(f"nubes idénticas entre splits: {dup}")
    rep["fails"], rep["warnings"] = fails, warns
    (d / "artifacts").mkdir(exist_ok=True)
    (d / "artifacts" / "check_fixed_split.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[CHECK] {d}\n  n={rep['n']} N={rep['N']} C={C}")
    for s in SPLITS:
        c = rep["classes"][s]; print(f"  {s}: bg={c['bg_frac']*100:.1f}% clases={c['present']}/{C} only-bg={c['samples_with_only_bg']} con d21={c['n_samples_with_d21']}")
    if "alignment" in rep: print("  alineación:", {k: round(v['mean'], 3) for k, v in rep['alignment']['groups'].items()}, "->", rep["alignment"]["verdict"])
    for w in warns: print("  [AVISO]", w)
    for f in fails: print("  [FALLO]", f)
    print("  RESULTADO:", "OK" if not fails else "FALLO")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
