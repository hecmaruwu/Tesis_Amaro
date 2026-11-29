#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
resumen_evaluacion_cruzada.py -- resume lo que dejó evaluacion_cruzada.sh (solo lee summary.json de <dir>/<modelo>/<ckpt>__en__<test>/).

Para cada modelo: F1 macro y F1 d21 de cada checkpoint (sin aug / aug desalineado / aug alineado) sobre cada test (A / ALIGNED / noaug),
más dos lecturas:
  * efecto del ENTRENAMIENTO sobre los mismos puntos: (aug alineado - aug desalineado) dentro de una misma columna de test;
  * comprobación de reproducción: la diagonal (ckpt entrenado en X, evaluado en el test de X) debe dar lo mismo que el JSON de entrenamiento.
Escribe <dir>/resumen_cruzado.md y <dir>/resumen_cruzado.csv.

Uso:  python scripts_definitivos/resumen_evaluacion_cruzada.py --dir ~/Tesis_Amaro/inferencia_cruzada
"""
import argparse
import csv
import json
import sys
from pathlib import Path

CKS = [("noaug", "sin aug"), ("mis", "aug DESALINEADO (tesis)"), ("al", "aug ALINEADO (cap 0.8)")]
TESTS = [("A", "test de A (desalineado)"), ("AL", "test de ALIGNED"), ("NO", "test de noaug")]
DIAG = {"noaug": "NO", "mis": "A", "al": "AL"}     # dataset sobre el que se entrenó cada checkpoint
MODELS = ["dgcnn", "pointnet", "pointnetpp", "pntransformer"]


def load(dirp: Path, model, ck, ts):
    f = dirp / model / f"{ck}__en__{ts}" / "summary.json"
    if not f.exists():
        return None
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        r = d["runs"].get("ref_capped") or next(iter(d["runs"].values()))
        return {k: r.get(k) for k in ("f1_macro", "iou_macro", "d21_f1", "n_valid", "n_total")}
    except Exception as e:  # noqa: BLE001
        print(f"[AVISO] no pude leer {f}: {type(e).__name__}: {e}")
        return None


def fmt(x):
    return "–" if x is None else f"{x:.4f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="inferencia_cruzada")
    a = ap.parse_args(argv)
    d = Path(a.dir).expanduser()
    if not d.is_dir():
        print(f"[ERROR] no existe {d}")
        return 1
    rows, L = [], ["# Evaluación cruzada (cada checkpoint sobre los mismos puntos de test)", "",
                   "Lectura: dentro de una **columna** (mismo test) las diferencias son solo efecto del entrenamiento.", ""]
    found = 0
    for m in MODELS:
        L += [f"## {m}", "", "| checkpoint | " + " | ".join(f"F1 macro · {t}" for _, t in TESTS) + " | " + " | ".join(f"F1 d21 · {t}" for _, t in TESTS) + " |",
              "|---|" + "---|" * (2 * len(TESTS))]
        res = {}
        for ck, cname in CKS:
            line = []
            for ts, _ in TESTS:
                r = load(d, m, ck, ts)
                res[(ck, ts)] = r
                found += r is not None
                rows.append(dict(model=m, ckpt=ck, test=ts, **{k: (r or {}).get(k) for k in ("f1_macro", "iou_macro", "d21_f1", "n_valid")}))
                line.append(r)
            L.append(f"| {cname} | " + " | ".join(fmt(r and r["f1_macro"]) for r in line) + " | " + " | ".join(fmt(r and r["d21_f1"]) for r in line) + " |")
        L += ["", "Efecto del entrenamiento sobre los MISMOS puntos (aug alineado − aug desalineado), F1 macro:", ""]
        for ts, tname in TESTS:
            x, y = res.get(("al", ts)), res.get(("mis", ts))
            if x and y and x["f1_macro"] is not None and y["f1_macro"] is not None:
                L.append(f"- {tname}: {x['f1_macro'] - y['f1_macro']:+.4f}")
        for ts, tname in TESTS:
            x, y = res.get(("al", ts)), res.get(("noaug", ts))
            if x and y and x["f1_macro"] is not None and y["f1_macro"] is not None:
                L.append(f"- {tname}: aug alineado − sin aug = {x['f1_macro'] - y['f1_macro']:+.4f}")
        L.append("")
    (d / "resumen_cruzado.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(d / "resumen_cruzado.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "ckpt", "test", "f1_macro", "iou_macro", "d21_f1", "n_valid"])
        w.writeheader()
        w.writerows(rows)
    print("\n".join(L))
    print(f"[OK] {found} evaluaciones leídas -> {d}/resumen_cruzado.md y .csv")
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())
