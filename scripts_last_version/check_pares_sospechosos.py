#!/usr/bin/env python3
"""
Inspecciona los pares test/val <-> train que la «huella» marcó como parecidos (dentro de UNA partición)
y decide si son casi-duplicados reales o coincidencias.
Para cada par calcula:
  - distancia de huella (media/desv. de XYZ con 200k puntos)
  - chamfer: distancia media al vecino más cercano entre las dos nubes (subconjunto de --n_pts puntos)
  - distancia L1 entre los histogramas de etiquetas por clase (proporción de puntos por clase)
y lo compara con una línea base: el mismo par contra OTROS casos de train (el siguiente más parecido y 5 al azar).
Interpretación: un casi-duplicado real tiene chamfer y L1 mucho menores que la línea base.
Requiere numpy y scipy. Carga X_test/X_val/X_train de 200k (~1.8 GB el train).
Uso:
  PYTHONPATH=~/np1264 python scripts_last_version/check_pares_sospechosos.py \
     --dir data/Teeth_3ds/merged_200000_safe_excl_wisdom_upper_only_splitseed42 --split test
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def fp_all(X):
    out = []
    for i in range(X.shape[0]):
        x = X[i].astype(np.float64)
        out.append(np.concatenate([x.mean(0), x.std(0)]))
    return np.stack(out)


def pdist(A, B):
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))


def chamfer(a, b, n, rng):
    ia = rng.choice(a.shape[0], min(n, a.shape[0]), replace=False)
    ib = rng.choice(b.shape[0], min(n, b.shape[0]), replace=False)
    A, B = a[ia], b[ib]
    d1 = cKDTree(B).query(A)[0].mean()
    d2 = cKDTree(A).query(B)[0].mean()
    return float(0.5 * (d1 + d2))


def hist(y, C):
    h = np.bincount(np.asarray(y).reshape(-1).astype(np.int64), minlength=C).astype(np.float64)
    return h / h.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--n_pts", type=int, default=6000)
    ap.add_argument("--max_pairs", type=int, default=20)
    a = ap.parse_args()
    d = Path(a.dir)
    rng = np.random.default_rng(0)

    Xtr = np.load(d / "X_train.npz")["X"]; Ytr = np.load(d / "Y_train.npz")["Y"]
    Xs = np.load(d / f"X_{a.split}.npz")["X"]; Ys = np.load(d / f"Y_{a.split}.npz")["Y"]
    Xo = np.load(d / ("X_val.npz" if a.split == "test" else "X_test.npz"))["X"]
    C = int(max(Ytr.max(), Ys.max())) + 1

    Ftr, Fs, Fo = fp_all(Xtr), fp_all(Xs), fp_all(Xo)
    allf = np.concatenate([Fs, Fo]); D = pdist(allf, allf); np.fill_diagonal(D, np.inf)
    scale = float(np.median(D.min(1))); thr = a.frac * scale
    print(f"[huella] separación típica = {scale:.5f}; umbral = {thr:.5f}")

    Dst = pdist(Fs, Ftr)
    nn = Dst.argmin(1); d1 = Dst.min(1)
    flagged = np.where(d1 < thr)[0]
    print(f"[{a.split}] casos con vecino en train bajo el umbral: {len(flagged)} de {Xs.shape[0]}")
    htr = np.stack([hist(Ytr[i], C) for i in range(Ytr.shape[0])])

    print(f"\n{'idx_'+a.split:>8s} {'idx_train':>9s} {'d_huella':>9s} | {'chamfer':>9s} {'base_med':>9s} {'ratio':>6s} | {'L1_etiq':>8s} {'base_med':>9s} {'ratio':>6s} | {'bg_par':>13s}")
    ratios = []
    for i in flagged[: a.max_pairs]:
        j = int(nn[i])
        ch = chamfer(Xs[i], Xtr[j], a.n_pts, rng)
        order = np.argsort(Dst[i])
        base_idx = [int(order[1])] + [int(k) for k in rng.choice(Xtr.shape[0], 5, replace=False)]
        base_idx = [k for k in base_idx if k != j][:6]
        chb = float(np.median([chamfer(Xs[i], Xtr[k], a.n_pts, rng) for k in base_idx]))
        hs = hist(Ys[i], C)
        l1 = float(np.abs(hs - htr[j]).sum())
        l1b = float(np.median([np.abs(hs - htr[k]).sum() for k in base_idx]))
        ratios.append(ch / (chb + 1e-12))
        bgs, bgt = float((Ys[i] == 0).mean()), float((Ytr[j] == 0).mean())
        nota = "  <- TODO FONDO (sin dientes)" if (bgs > 0.999 or bgt > 0.999) else ""
        print(f"{i:8d} {j:9d} {d1[i]:9.5f} | {ch:9.5f} {chb:9.5f} {ch/(chb+1e-12):6.2f} | {l1:8.4f} {l1b:9.4f} {l1/(l1b+1e-12):6.2f} | {bgs:5.2f}/{bgt:5.2f}{nota}")
    print("\nNota: si el par incluye una muestra con 100% fondo (sin dientes), la comparación de etiquetas no informa nada;")
    print("      mira solo el chamfer. Esas muestras se ignoran en las métricas (ignored_rows).")
    if ratios:
        print(f"\nratio chamfer (par / línea base): mediana={np.median(ratios):.2f}  mínimo={min(ratios):.2f}")
        print("Lectura: ratio << 1 (p. ej. < 0.3) en casi todos = casi-duplicados reales (la misma arcada u otra toma del mismo paciente).")
        print("         ratio ≈ 1 = coincidencia de la huella (arcadas distintas con media/desviación parecidas).")


if __name__ == "__main__":
    main()
