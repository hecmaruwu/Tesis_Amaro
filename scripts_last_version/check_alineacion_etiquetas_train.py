#!/usr/bin/env python3
"""
Comprueba si las etiquetas de cada muestra de TRAIN están alineadas con su geometría.

Idea: en una arcada bien etiquetada, casi todos los puntos comparten etiqueta con su vecino
más cercano (~0.97+). Si las etiquetas fueron barajadas respecto a los puntos, ese valor cae
a ≈ sum_c p_c^2 (≈0.65 con 80 % de fondo).

Uso:
  python check_alineacion_etiquetas_train.py --data_dir data/Teeth_3ds/fixed_split/8192/<dataset> --n_orig 760
(n_orig = nº de muestras originales de train; las siguientes son las aumentadas, en bloques)
"""
import argparse
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree


def nn_agreement(x, y):
    tree = cKDTree(x)
    _, idx = tree.query(x, k=2)           # idx[:,0] es el propio punto
    return float((y == y[idx[:, 1]]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--n_orig", type=int, required=True)
    ap.add_argument("--n_check", type=int, default=30, help="muestras a revisar por bloque")
    a = ap.parse_args()

    d = Path(a.data_dir)
    X = np.load(d / "X_train.npz")["X"]
    Y = np.load(d / "Y_train.npz")["Y"]
    M = X.shape[0]
    print(f"X_train={X.shape}  Y_train={Y.shape}  n_orig={a.n_orig}  bloques={M / a.n_orig:.2f}")

    rng = np.random.default_rng(0)
    nb = M // a.n_orig
    for b in range(nb):
        lo, hi = b * a.n_orig, (b + 1) * a.n_orig
        rows = rng.choice(np.arange(lo, hi), size=min(a.n_check, hi - lo), replace=False)
        vals = [nn_agreement(X[r].astype(np.float32), Y[r].astype(np.int64)) for r in rows]
        name = "ORIGINALES" if b == 0 else f"AUMENTADO #{b}"
        print(f"{name:14s} acuerdo vecino-más-cercano: media={np.mean(vals):.3f}  min={np.min(vals):.3f}  max={np.max(vals):.3f}")

    print("\nInterpretación: ≈0.95+ => etiquetas alineadas con la geometría; ≈0.6-0.7 => etiquetas barajadas.")


if __name__ == "__main__":
    main()
