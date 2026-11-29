#!/usr/bin/env python3
"""
Compara train/val/test entre particiones SIN necesitar index_*.csv.
Idea: cada caso (arcada) tiene una «huella» = media y desviación estándar de sus coordenadas XYZ
(6 números). Aunque dos datasets submuestreen distinto, la huella del mismo caso casi no cambia;
la de casos distintos sí. Se compara por vecino más cercano en huella.
Para train solo se usan las primeras --n_orig filas (los originales; las demás son copias aumentadas).
Requiere numpy. Uso:
  PYTHONPATH=~/np1264 python scripts_last_version/check_splits_por_huella.py \
     --base data/Teeth_3ds/fixed_split/8192 --pattern "upper_only_splitseed{s}_subseed42" --seeds 1 7 21 42 100
"""
import argparse, itertools
from pathlib import Path
import numpy as np


def fingerprint(X):
    X = np.asarray(X, dtype=np.float64)
    return np.concatenate([X.mean(axis=1), X.std(axis=1)], axis=1)  # [M,6]


def load_fp(d: Path, split: str, n_max=None):
    z = np.load(d / f"X_{split}.npz")
    X = z["X"]
    if n_max is not None:
        X = X[:n_max]
    return fingerprint(X)


def pdist(A, B):
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))


def self_scale(F):
    D = pdist(F, F)
    np.fill_diagonal(D, np.inf)
    return float(np.median(D.min(axis=1)))


def count_matches(A, B, scale, frac=0.25):
    """casos de A que tienen un par en B con distancia < frac * escala de separación entre casos distintos."""
    D = pdist(A, B)
    d1 = D.min(axis=1)
    return int((d1 < frac * scale).sum()), d1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--pattern", default="upper_only_splitseed{s}_subseed42")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 7, 21, 42, 100])
    ap.add_argument("--n_orig", type=int, default=760)
    ap.add_argument("--frac", type=float, default=0.25)
    a = ap.parse_args()

    fps = {}
    for s in a.seeds:
        d = Path(a.base) / a.pattern.format(s=s)
        fps[s] = {"train": load_fp(d, "train", a.n_orig), "val": load_fp(d, "val"), "test": load_fp(d, "test")}
        print(f"[carga] seed{s}: train(orig)={fps[s]['train'].shape[0]} val={fps[s]['val'].shape[0]} test={fps[s]['test'].shape[0]}")

    allfp = np.concatenate([fps[a.seeds[0]][k] for k in ("train", "val", "test")])
    sc = self_scale(allfp)
    print(f"\n[huella] separación típica entre casos distintos (mediana de dist. al vecino más cercano): {sc:.5f}")
    print(f"[huella] se considera «mismo caso» si la distancia < {a.frac} x esa separación = {a.frac*sc:.5f}")
    print("         (si la separación es ≈0, las coordenadas probablemente están normalizadas por muestra y esta huella no sirve)")

    print("\n== Dentro de cada partición: casos compartidos entre splits (debe ser 0) ==")
    for s in a.seeds:
        tr, va, te = fps[s]["train"], fps[s]["val"], fps[s]["test"]
        c_vt, _ = count_matches(va, tr, sc, a.frac)
        c_et, _ = count_matches(te, tr, sc, a.frac)
        c_ev, _ = count_matches(te, va, sc, a.frac)
        print(f"seed{s:<4d} val∩train={c_vt}  test∩train={c_et}  test∩val={c_ev}")

    print("\n== TEST: casos compartidos entre particiones ==")
    for x, y in itertools.combinations(a.seeds, 2):
        c, d1 = count_matches(fps[x]["test"], fps[y]["test"], sc, a.frac)
        print(f"seed{x:<4d} vs seed{y:<4d}: {c:3d} compartidos de {fps[x]['test'].shape[0]}"
              f"   (idénticos: {c == fps[x]['test'].shape[0] == fps[y]['test'].shape[0]})")

    print("\n== VAL: casos compartidos entre particiones ==")
    for x, y in itertools.combinations(a.seeds, 2):
        c, _ = count_matches(fps[x]["val"], fps[y]["val"], sc, a.frac)
        print(f"seed{x:<4d} vs seed{y:<4d}: {c:3d} compartidos de {fps[x]['val'].shape[0]}")

    print("\n== Calidad de la huella: distancia al vecino más cercano de los tests (los pares compartidos deben quedar muy por debajo del umbral) ==")
    x, y = a.seeds[0], a.seeds[-1]
    _, d1 = count_matches(fps[x]["test"], fps[y]["test"], sc, a.frac)
    print(f"seed{x} vs seed{y}: min={d1.min():.5f}  p10={np.percentile(d1,10):.5f}  mediana={np.median(d1):.5f}  umbral={a.frac*sc:.5f}")


if __name__ == "__main__":
    main()
