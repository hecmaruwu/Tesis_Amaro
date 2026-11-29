#!/usr/bin/env python3
"""
Recupera qué carpeta (código de paciente) hay en cada fila de X_train/X_val/X_test de un merged_*_splitseed{s}.
El constructor del merged recorre las carpetas en orden alfabético, y reparte con np.random.seed(seed) +
np.random.shuffle(arange(n)) -> 80/10/10. Como eso es determinista, se puede reconstruir. La reconstrucción
se VERIFICA comparando la huella (media/desv. de XYZ) de la carpeta con la de la fila del merged.
Solo lectura: no modifica nada. Escribe index_{train,val,test}.csv en --out_dir (una carpeta aparte).
Uso:
  PYTHONPATH=~/np1264 python scripts_last_version/recuperar_nombres_casos.py \
    --root data/Teeth_3ds/processed_struct_safe/200000/upper \
    --merged_dir data/Teeth_3ds/merged_200000_safe_excl_wisdom_upper_only_splitseed1 --seed 1 \
    --out_dir ~/trazabilidad_splitseed1 --pairs "val:2:train:537,val:11:train:413"
"""
import argparse, csv
from pathlib import Path
import numpy as np


def normalize(p):
    p = np.asarray(p, np.float32)
    p = p - p.mean(axis=0, keepdims=True)
    m = np.linalg.norm(p, axis=1).max()
    return p / m if m > 0 else p


def fp(x):
    x = np.asarray(x, np.float64)
    return np.concatenate([x.mean(0), x.std(0)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="carpeta con una subcarpeta por caso (point_cloud.npy, labels.npy)")
    ap.add_argument("--merged_dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pairs", default="", help='p.ej. "val:2:train:537,test:5:train:100"')
    ap.add_argument("--n_verify", type=int, default=6)
    a = ap.parse_args()

    root = Path(a.root)
    names = sorted(d.name for d in root.iterdir() if d.is_dir() and (d / "point_cloud.npy").exists())
    n = len(names)
    print(f"[carpetas válidas] {n}")

    np.random.seed(a.seed)
    idx = np.arange(n)
    np.random.shuffle(idx)
    n_train, n_val = int(0.8 * n), int(0.1 * n)
    sel = {"train": idx[:n_train], "val": idx[n_train:n_train + n_val], "test": idx[n_train + n_val:]}

    merged = Path(a.merged_dir)
    ok_all = True
    for split in ("train", "val", "test"):
        X = np.load(merged / f"X_{split}.npz")["X"]
        if X.shape[0] != len(sel[split]):
            print(f"[AVISO] {split}: el merged tiene {X.shape[0]} filas y la reconstrucción {len(sel[split])}")
            ok_all = False
            continue
        rows = np.linspace(0, X.shape[0] - 1, min(a.n_verify, X.shape[0])).astype(int)
        diffs = []
        for r in rows:
            pc = np.load(root / names[sel[split][r]] / "point_cloud.npy")
            diffs.append(float(np.abs(fp(normalize(pc)) - fp(X[r])).max()))
        mx = max(diffs)
        print(f"[verificación {split}] filas {rows.tolist()}  diferencia máx. de huella = {mx:.2e}  -> {'OK' if mx < 1e-3 else 'NO COINCIDE'}")
        ok_all &= mx < 1e-3
        del X

    out = Path(a.out_dir).expanduser(); out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        with open(out / f"index_{split}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["row_i", "sample_name"])
            for i, k in enumerate(sel[split]):
                w.writerow([i, names[k]])
    print(f"[escrito] {out}/index_{{train,val,test}}.csv")

    if a.pairs:
        print("\n== Pares pedidos ==")
        for tok in a.pairs.split(","):
            s1, r1, s2, r2 = tok.strip().split(":")
            n1 = names[sel[s1][int(r1)]]; n2 = names[sel[s2][int(r2)]]
            print(f"{s1}[{r1}] = {n1}   <->   {s2}[{r2}] = {n2}")
    print("\nSi alguna verificación dice NO COINCIDE, los nombres NO son confiables (otra versión del constructor o del orden).")
    if not ok_all:
        print("[ATENCIÓN] hubo diferencias o tamaños distintos.")


if __name__ == "__main__":
    main()
