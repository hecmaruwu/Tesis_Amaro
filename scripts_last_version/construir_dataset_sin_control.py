#!/usr/bin/env python3
"""
Construye un dataset de 8192 puntos SIN control de fondo (muestreo uniforme natural desde el
merged de 200k) y SIN aumentación, para entrenar/evaluar sin ningún control en train/val/test.

Salida: X_train/Y_train/X_val/Y_val/X_test/Y_test .npz (clave "X"/"Y"), que es lo único que
leen los scripts de entrenamiento (NPZDataset).

Uso (con el numpy limpio aparte, si el entorno sigue con el problema de numpy):
  PYTHONPATH=~/np1264 python scripts_last_version/construir_dataset_sin_control.py \
    --merged_dir data/Teeth_3ds/merged_200000_safe_excl_wisdom_upper_only \
    --out_dir data/Teeth_3ds/fixed_split/8192/random_upper_only_seed42_NATURAL_noaug \
    --N 8192 --seed 42

Opciones:
  --cap_train 0.8   aplica el control de fondo SOLO a train (val/test quedan naturales).
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def subsample_nocap(points, labels, N, rng):
    n = points.shape[0]
    sel = rng.choice(n, N, replace=(n < N))
    return points[sel], labels[sel]


def subsample_with_cap(points, labels, N, cap_bg_frac, bg_id, rng):
    """Misma lógica que subsample_with_cap de augmentation_and_split_paperlike_v3.py."""
    n = points.shape[0]
    idx_all = np.arange(n, dtype=np.int64)
    idx_bg = idx_all[labels == bg_id]
    idx_fg = idx_all[labels != bg_id]
    max_bg = int(round(float(cap_bg_frac) * N))
    take_bg = min(max_bg, idx_bg.size)
    rem = N - take_bg
    sel_bg = rng.choice(idx_bg, take_bg, replace=False) if take_bg > 0 else np.empty((0,), np.int64)
    if idx_fg.size > 0:
        sel_fg = rng.choice(idx_fg, rem, replace=(idx_fg.size < rem))
    else:
        sel_fg = rng.choice(idx_bg if idx_bg.size > 0 else idx_all, rem, replace=True)
    sel = np.concatenate([sel_bg, sel_fg])
    return points[sel], labels[sel]


def build(Xm, Ym, N, seed, cap, bg):
    M = Xm.shape[0]
    Xo = np.empty((M, N, 3), dtype=np.float32)
    Yo = np.empty((M, N), dtype=np.int64)
    for i in range(M):
        rng = np.random.default_rng([int(seed), int(i)])
        x = np.asarray(Xm[i], dtype=np.float32)
        y = np.asarray(Ym[i]).astype(np.int64).ravel()
        if cap is None:
            Xo[i], Yo[i] = subsample_nocap(x, y, N, rng)
        else:
            Xo[i], Yo[i] = subsample_with_cap(x, y, N, cap, bg, rng)
    return Xo, Yo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--N", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bg", type=int, default=0)
    ap.add_argument("--cap_train", type=float, default=None,
                    help="control de fondo solo en train (val/test naturales). Por defecto: ninguno")
    a = ap.parse_args()

    src, out = Path(a.merged_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        Xm = np.load(src / f"X_{split}.npz")["X"]
        Ym = np.load(src / f"Y_{split}.npz")["Y"]
        cap = a.cap_train if split == "train" else None
        X, Y = build(Xm, Ym, a.N, a.seed, cap, a.bg)
        np.savez_compressed(out / f"X_{split}.npz", X=X)
        np.savez_compressed(out / f"Y_{split}.npz", Y=Y)
        print(f"[{split}] X={X.shape} Y={Y.shape} | bg tras muestreo = {(Y == a.bg).mean() * 100:.2f}% "
              f"| bg natural = {(np.asarray(Ym) == a.bg).mean() * 100:.2f}% | cap={cap}")
        del Xm, Ym, X, Y
    print(f"[OK] dataset en {out}")


if __name__ == "__main__":
    sys.exit(main())
