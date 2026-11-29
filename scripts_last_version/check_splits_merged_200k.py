#!/usr/bin/env python3
"""
Compara las particiones usando los datasets de 200k puntos (merged_200000_..._splitseed{s}).
Dos pruebas por caso:
  (1) EXACTA: hash de los primeros --n_hash puntos (si el muestreo de 200k fue determinista por caso,
      el mismo caso queda idéntico en todas las particiones).
  (2) HUELLA: media y desviación estándar de las coordenadas con los 200k puntos (ruido ~25x menor que con 8192).
Reporta cuántos casos de test/val se comparten entre particiones y, con --with_train, los cruces dentro de cada partición.
Requiere numpy. Cada X_test.npz pesa ~230 MB descomprimido; X_train ~1.8 GB (solo con --with_train).
Uso:
  PYTHONPATH=~/np1264 python scripts_last_version/check_splits_merged_200k.py \
     --base data/Teeth_3ds --pattern "merged_200000_safe_excl_wisdom_upper_only_splitseed{s}" --seeds 1 7 21 42 100
"""
import argparse, hashlib, itertools
from pathlib import Path
import numpy as np


def row_fp(x, n_hash):
    x = np.asarray(x)
    h = hashlib.sha1(np.ascontiguousarray(x[:n_hash]).astype(np.float32).tobytes()).hexdigest()
    xd = x.astype(np.float64)
    return h, np.concatenate([xd.mean(axis=0), xd.std(axis=0)])


def load_split(d: Path, split: str, n_hash: int, n_max=None):
    X = np.load(d / f"X_{split}.npz")["X"]
    if n_max is not None:
        X = X[:n_max]
    hs, fs = [], []
    for i in range(X.shape[0]):
        h, f = row_fp(X[i], n_hash)
        hs.append(h); fs.append(f)
    del X
    return hs, np.stack(fs)


def pdist(A, B):
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))


def match_counts(HA, FA, HB, FB, scale, frac):
    exact = len(set(HA) & set(HB))
    D = pdist(FA, FB)
    fp = int((D.min(axis=1) < frac * scale).sum())
    return exact, fp, D.min(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--pattern", default="merged_200000_safe_excl_wisdom_upper_only_splitseed{s}")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 7, 21, 42, 100])
    ap.add_argument("--n_hash", type=int, default=2000)
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--with_train", action="store_true")
    a = ap.parse_args()

    data = {}
    for s in a.seeds:
        d = Path(a.base) / a.pattern.format(s=s)
        print(f"[carga] seed{s}: {d}", flush=True)
        te = load_split(d, "test", a.n_hash)
        va = load_split(d, "val", a.n_hash)
        tr = load_split(d, "train", a.n_hash) if a.with_train else None
        data[s] = {"test": te, "val": va, "train": tr}
        print(f"         test={len(te[0])} val={len(va[0])}" + (f" train={len(tr[0])}" if tr else ""), flush=True)

    allf = np.concatenate([data[a.seeds[0]]["test"][1], data[a.seeds[0]]["val"][1]])
    D = pdist(allf, allf); np.fill_diagonal(D, np.inf)
    scale = float(np.median(D.min(axis=1)))
    print(f"\n[huella] separación típica entre casos distintos = {scale:.5f}; umbral «mismo caso» = {a.frac*scale:.5f}")

    for name in ("test", "val"):
        print(f"\n== {name.upper()}: casos compartidos entre particiones (exacto por hash | por huella) ==")
        for x, y in itertools.combinations(a.seeds, 2):
            H1, F1 = data[x][name]; H2, F2 = data[y][name]
            ex, fp, d1 = match_counts(H1, F1, H2, F2, scale, a.frac)
            print(f"seed{x:<4d} vs seed{y:<4d}: exacto={ex:3d}  huella={fp:3d}  de {len(H1)}"
                  f"   (dist. mínima {d1.min():.5f}, mediana {np.median(d1):.5f})")

    if a.with_train:
        print("\n== Dentro de cada partición (debe ser 0) ==")
        for s in a.seeds:
            (Hte, Fte), (Hva, Fva), (Htr, Ftr) = data[s]["test"], data[s]["val"], data[s]["train"]
            e1, f1, _ = match_counts(Hte, Fte, Htr, Ftr, scale, a.frac)
            e2, f2, _ = match_counts(Hva, Fva, Htr, Ftr, scale, a.frac)
            e3, f3, _ = match_counts(Hte, Fte, Hva, Fva, scale, a.frac)
            print(f"seed{s:<4d} test∩train exacto={e1} huella={f1} | val∩train exacto={e2} huella={f2} | test∩val exacto={e3} huella={f3}")
    print("\nInterpretación: si «exacto» y «huella» coinciden (≈5–15 de 95), las particiones son distintas y el solape es el esperado.")
    print("Si exacto=0 pero huella≈10: el muestreo de 200k no es determinista por caso; vale la huella.")
    print("Si ambos son 0 con distancia mínima > umbral: el chequeo no distingue; no concluir.")


if __name__ == "__main__":
    main()
