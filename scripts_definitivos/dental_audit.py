#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dental_audit.py  (numpy; scipy opcional)

Chequeo de ALINEACIÓN puntos <-> etiquetas, independiente de cómo se construyó el dataset.

Idea: en una nube dental bien etiquetada, el vecino más cercano de un punto casi siempre tiene la
MISMA etiqueta (coherencia espacial alta, típicamente > 0.9). Si las etiquetas de una muestra
aumentada quedaron desalineadas respecto de sus puntos (el defecto del constructor v3 original), la
coherencia cae a niveles de azar (~ suma de p_c^2 según las proporciones de clase).

  nn_label_coherence(X[N,3], Y[N])          -> float en [0,1]
  coherence_rows(X, Y, rows)                -> array
  audit_alignment(X, Y, index_rows, ...)    -> dict (originales vs aumentadas), con veredicto
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

try:  # scipy es opcional
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except Exception:  # noqa: BLE001
    HAS_SCIPY = False


def _nn_numpy(X: np.ndarray, chunk: int = 512) -> np.ndarray:
    n = X.shape[0]
    out = np.empty(n, dtype=np.int64)
    sq = (X ** 2).sum(1)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        d = sq[s:e, None] + sq[None, :] - 2.0 * X[s:e] @ X.T
        d[np.arange(e - s), np.arange(s, e)] = np.inf
        out[s:e] = d.argmin(1)
    return out


def nn_label_coherence(X: np.ndarray, Y: np.ndarray, use_scipy: bool = True) -> float:
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y).reshape(-1)
    if X.shape[0] != Y.shape[0] or X.shape[0] < 2:
        raise ValueError(f"X {X.shape} e Y {Y.shape} no calzan")
    if use_scipy and HAS_SCIPY:
        _, nn = cKDTree(X).query(X, k=2)
        nn = nn[:, 1]
    else:
        nn = _nn_numpy(X)
    return float((Y == Y[nn]).mean())


def coherence_rows(X: np.ndarray, Y: np.ndarray, rows: Sequence[int]) -> np.ndarray:
    return np.array([nn_label_coherence(X[int(r)], Y[int(r)]) for r in rows], dtype=np.float64)


def audit_alignment(X: np.ndarray, Y: np.ndarray, aug_ids: Sequence[int], max_rows_per_group: int = 64,
                    drop_tol: float = 0.10, seed: int = 0) -> Dict:
    """
    X [n,N,3], Y [n,N]; aug_ids[i] = 0 para originales, 1..K para copias aumentadas.
    Veredicto OK si la coherencia media de cada bloque aumentado no baja más de `drop_tol` (absoluto)
    respecto de la de los originales. Sin originales o sin aumentadas -> 'n/a'.
    """
    aug_ids = np.asarray(list(aug_ids), dtype=int)
    rng = np.random.default_rng(seed)
    out: Dict = {"groups": {}, "verdict": "n/a", "drop_tol": float(drop_tol)}
    for a in sorted(set(aug_ids.tolist())):
        rows = np.where(aug_ids == a)[0]
        if rows.size > max_rows_per_group:
            rows = np.sort(rng.choice(rows, size=max_rows_per_group, replace=False))
        c = coherence_rows(X, Y, rows)
        out["groups"][str(a)] = {"n_checked": int(rows.size), "mean": float(c.mean()), "min": float(c.min())}
    if "0" in out["groups"] and len(out["groups"]) > 1:
        base = out["groups"]["0"]["mean"]
        bad = [g for g, v in out["groups"].items() if g != "0" and v["mean"] < base - drop_tol]
        out["base_mean"] = base
        out["bad_groups"] = bad
        out["verdict"] = "FAIL" if bad else "OK"
    return out
