"""
Generador de datos sintéticos "dentales" para las pruebas (numpy puro).

Cada muestra es una arcada superior en forma de herradura con 14 dientes (FDI 11-17, 21-27) más fondo
(encía/paladar, etiqueta 0). Las ids originales son las FDI, así que el mapa global ordenado produce
exactamente 15 clases con d11=1, d21=8, d22=9 como en la tesis.
"""
import json
from pathlib import Path
import numpy as np

FDI = [0] + [11, 12, 13, 14, 15, 16, 17] + [21, 22, 23, 24, 25, 26, 27]


def make_arch(rng, n_points=4000, drop_teeth=None):
    a, b = rng.uniform(0.8, 1.2), rng.uniform(0.9, 1.3)
    n_bg = int(n_points * rng.uniform(0.45, 0.6))
    n_t = n_points - n_bg
    # --- dientes: t en [0,1]; mitad derecha 17..11, mitad izquierda 21..27
    t = rng.random(n_t)
    seg = np.minimum((t * 14).astype(int), 13)
    right = seg < 7
    tooth_rank = np.where(right, 6 - seg, seg - 7)          # 0 = incisivo central
    fdi = np.where(right, 11 + tooth_rank, 21 + tooth_rank)
    th = np.pi * (0.06 + 0.88 * t)
    rad = 1.0 + rng.normal(0, 0.03, n_t)
    z = rng.uniform(0.0, 0.35, n_t)
    px = a * rad * np.cos(th); py = b * rad * np.sin(th)
    P_t = np.stack([px, py, z], 1); L_t = fdi
    if drop_teeth:
        for d in drop_teeth:
            L_t = np.where(L_t == d, 0, L_t)
    # --- fondo: encía / paladar
    tb = rng.random(n_bg)
    thb = np.pi * (0.04 + 0.92 * tb)
    radb = rng.uniform(0.55, 1.35, n_bg)
    zb = rng.uniform(-0.45, 0.08, n_bg)
    P_b = np.stack([a * radb * np.cos(thb), b * radb * np.sin(thb), zb], 1)
    P = np.concatenate([P_t, P_b], 0).astype(np.float32)
    L = np.concatenate([L_t, np.zeros(n_bg, int)], 0).astype(np.int32)
    perm = rng.permutation(P.shape[0])
    return P[perm], L[perm]


def random_pose(P, rng):
    ang = rng.uniform(-0.6, 0.6)
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    return (P @ R.T) * rng.uniform(15, 35) + rng.uniform(-20, 20, 3).astype(np.float32)


def write_processed(root: Path, n_samples=40, n_points=4000, seed=0, jaw="upper", layout="A", prefix="case"):
    rng = np.random.default_rng(seed)
    base = Path(root) / (str(n_points) if layout == "A" else "") / jaw
    for i in range(n_samples):
        drop = list(rng.choice([11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27], size=rng.integers(0, 3), replace=False))
        # garantizar que las 15 clases aparezcan en el dataset: no se descartan dientes en las primeras muestras
        P, L = make_arch(rng, n_points, None if i < 8 else drop)
        P = random_pose(P, rng)
        d = base / f"{prefix}{i:03d}"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "point_cloud.npy", P.astype(np.float32))
        np.save(d / "labels.npy", L.astype(np.int32))
    return base
