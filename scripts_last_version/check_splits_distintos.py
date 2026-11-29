#!/usr/bin/env python3
"""
Compara las 5 particiones (splitseed*) usando los index_{train,val,test}.csv (columna sample_name).
Solo usa la librería estándar (sin numpy/pandas).
Uso:
  python scripts_last_version/check_splits_distintos.py \
      --base data/Teeth_3ds/fixed_split/8192 --pattern "upper_only_splitseed{s}_subseed42" --seeds 1 7 21 42 100
Opcional: --extra RUTA_DATASET  (p.ej. el dataset base/natural) para compararlo también.
"""
import argparse, csv, itertools
from pathlib import Path


def read_names(d: Path, split: str):
    p = d / f"index_{split}.csv"
    if not p.exists():
        return None
    with open(p, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        key = None
        for k in ("sample_name", "sample", "name", "patient"):
            if r.fieldnames and k in r.fieldnames:
                key = k
                break
        if key is None:
            return None
        return [row[key].strip() for row in r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--pattern", default="upper_only_splitseed{s}_subseed42")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 7, 21, 42, 100])
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()

    sets = {}
    for s in a.seeds:
        d = Path(a.base) / a.pattern.format(s=s)
        sets[f"seed{s}"] = d
    for i, e in enumerate(a.extra):
        sets[f"extra{i}:{Path(e).name}"] = Path(e)

    data = {}
    for name, d in sets.items():
        sp = {}
        for split in ("train", "val", "test"):
            names = read_names(d, split)
            sp[split] = names
        data[name] = sp
        if any(v is None for v in sp.values()):
            print(f"[AVISO] {name}: faltan index_*.csv o no tienen columna sample_name en {d}")

    print("\n== Tamaños (filas del index; train incluye copias aumentadas si el dataset las tiene) y casos únicos ==")
    for name, sp in data.items():
        row = []
        for split in ("train", "val", "test"):
            n = sp[split]
            row.append(f"{split}: {len(n)} filas / {len(set(n))} únicos" if n is not None else f"{split}: sin index")
        print(f"{name:28s} " + " | ".join(row))

    print("\n== Disjunción dentro de cada partición (debe ser 0 en los tres cruces) ==")
    for name, sp in data.items():
        if all(sp[k] is not None for k in sp):
            tr, va, te = (set(sp[k]) for k in ("train", "val", "test"))
            print(f"{name:28s} train∩val={len(tr & va)}  train∩test={len(tr & te)}  val∩test={len(va & te)}")

    print("\n== Solapamiento de TEST entre particiones (casos de test compartidos) ==")
    names = [n for n, sp in data.items() if sp["test"] is not None]
    for x, y in itertools.combinations(names, 2):
        tx, ty = set(data[x]["test"]), set(data[y]["test"])
        print(f"{x:20s} vs {y:20s}: {len(tx & ty):3d} compartidos de {len(tx)}  (idénticos: {tx == ty})")

    print("\n== Solapamiento de VAL entre particiones ==")
    names = [n for n, sp in data.items() if sp["val"] is not None]
    for x, y in itertools.combinations(names, 2):
        vx, vy = set(data[x]["val"]), set(data[y]["val"])
        print(f"{x:20s} vs {y:20s}: {len(vx & vy):3d} compartidos de {len(vx)}  (idénticos: {vx == vy})")

    print("\n== Casos de test de una partición que están en TRAIN de otra (esperable: sí; solo informativo) ==")
    names = [n for n, sp in data.items() if sp["test"] is not None and sp["train"] is not None]
    for x, y in itertools.permutations(names, 2):
        k = len(set(data[x]["test"]) & set(data[y]["train"]))
        print(f"test({x}) en train({y}): {k}")


if __name__ == "__main__":
    main()
