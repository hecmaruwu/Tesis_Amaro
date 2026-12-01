#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_aggregate_kfold.py  -- ETAPA 7 (propuesta 1-dic-2026): agrega los resultados del k-fold por paciente. SOLO LECTURA.

Lee, para cada modelo x fold, lo que dejan run_kfold.sh e infer_test_sin_control_fondo.py:
    <infer_root>/<corrida>/summary.json  y  per_sample_<tag>.csv
    <data_root>/random_upper_only_<ktag>_f<i>_subseed42_<aug2_ALIGNED[_NATURAL]>/index_test.csv   (nombres de caso)
y escribe (solo en --out_dir, que no puede existir con contenido):
    kfold_por_fold.csv       una fila por modelo x fold con las tres métricas (tesis, estricta, estándar)
    kfold_resumen_modelos.csv  media ± desviación entre folds y media sobre casos con IC95 bootstrap
    kfold_pares.csv          diferencias pareadas A-B: por fold (media, sd, folds ganados, p exacto del signo)
                             y por caso (media, IC95 bootstrap pareado, P(dif <= 0))
    kfold_por_caso.csv       métrica de tesis y estricta por caso y modelo (los ~950 casos fuera de muestra)
    KFOLD_RESUMEN.md         lo mismo en tablas legibles + verificaciones (cada caso es test una sola vez, etc.)

Las tres métricas (ver informe, sec. 19):
    tesis     f1_macro, d21_f1, iou_macro        por muestra, sobre dientes, fondo real enmascarado
    estricta  f1_macro_withbg, d21_f1_withbg     igual, pero el fondo predicho como diente cuenta como error
    estándar  oa_all, miou_all_classes, miou_teeth_withbg, iou_bg   matriz de confusión acumulada con fondo

Nota estadística: los k folds NO son independientes (comparten datos de entrenamiento) y k=5 da como mínimo p=0.0625 en
la prueba exacta del signo. Los IC por caso tratan los casos como independientes y no incluyen la varianza de
entrenamiento: úsense como descripción, no como prueba. Solo numpy + biblioteca estándar.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from math import comb
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dental_trace as dt  # noqa: E402

MODEL_PREFIX = {"pointnet": "exp03", "transformer": "exp13", "pointnetpp": "exp04", "dgcnn": "exp05"}
MODEL_LABEL = {"pointnet": "PointNet", "transformer": "PN-Transformer", "pointnetpp": "PointNet++", "dgcnn": "DGCNN"}
BG = {"cap08": ("cap08", "aug2_ALIGNED"), "nat": ("natural", "aug2_ALIGNED_NATURAL")}
CASE_METRICS = ("f1_macro", "d21_f1", "iou_macro", "f1_macro_withbg", "d21_f1_withbg")
STD_METRICS = ("oa_all", "miou_all_classes", "miou_teeth_withbg", "iou_bg")
FOLD_METRICS = CASE_METRICS + STD_METRICS
PAIR_METRICS = ("f1_macro", "f1_macro_withbg", "d21_f1", "iou_macro")


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load_run(infer_root: Path, run: str, data_dir: Path) -> Optional[Dict]:
    sj = infer_root / run / "summary.json"
    if not sj.exists():
        return None
    runs = json.loads(sj.read_text(encoding="utf-8")).get("runs", {})
    tag = "ref_capped" if "ref_capped" in runs else (next(iter(runs)) if len(runs) == 1 else None)
    if tag is None:
        raise SystemExit(f"[ERROR] {sj}: no sé qué corrida leer (claves: {list(runs)})")
    r = runs[tag]
    cp = infer_root / run / f"per_sample_{tag}.csv"
    if not cp.exists():
        raise SystemExit(f"[ERROR] falta {cp}")
    with cp.open(newline="", encoding="utf-8") as f:
        ps = list(csv.DictReader(f))
    ix = dt.read_index(dt.index_path(data_dir, "test"))
    names = {int(x["row_i"]): x["sample_name"] for x in ix}
    cases: Dict[str, Dict[str, float]] = {}
    for rec in ps:
        row = int(rec["row"])
        if row not in names:
            raise SystemExit(f"[ERROR] {cp}: fila {row} no existe en {dt.index_path(data_dir, 'test')}")
        cases[names[row]] = {m: _f(rec.get(m)) for m in CASE_METRICS}
    std = r.get("standard_accumulated", {}) or {}
    out = {"run": run, "tag": tag, "n_total": int(r.get("n_total", len(ix))), "n_valid": int(r.get("n_valid", len(cases))),
           "test_names": [x["sample_name"] for x in ix], "cases": cases, "std": {m: _f(std.get(m)) for m in STD_METRICS}}
    out["fold_means"] = {m: float(np.mean([c[m] for c in cases.values()])) if cases else float("nan") for m in CASE_METRICS}
    out["json_means"] = {m: _f(r.get(m)) for m in CASE_METRICS}
    return out


def boot_ci(v: np.ndarray, n_boot: int, seed: int) -> Tuple[float, float]:
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    t = min(wins, losses)
    return float(min(1.0, 2 * sum(comb(n, i) for i in range(t + 1)) / 2 ** n))


def fmt(x: float, d: int = 4) -> str:
    return "nan" if x != x else f"{x:.{d}f}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--infer_root", required=True, help="p. ej. outputs/inference_sin_cap/kfold5")
    ap.add_argument("--data_root", required=True, help="p. ej. data/Teeth_3ds/fixed_split/8192")
    ap.add_argument("--ktag", default="kfold5seed42")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--bg", choices=sorted(BG), default="cap08")
    ap.add_argument("--models", default="pointnet,transformer,pointnetpp,dgcnn")
    ap.add_argument("--assignment", default=None, help="CSV de 06_make_kfold.py: comprueba que cada test fue el asignado")
    ap.add_argument("--out_dir", required=True, help="carpeta NUEVA (no puede tener contenido)")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--boot_seed", type=int, default=0)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"[ERROR] {out_dir} ya tiene contenido: no se sobrescribe")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in MODEL_PREFIX:
            raise SystemExit(f"[ERROR] modelo desconocido {m}; use {sorted(MODEL_PREFIX)}")
    tag, suf = BG[args.bg]
    infer_root, data_root = Path(args.infer_root), Path(args.data_root)
    k = int(args.k)

    runs: Dict[str, Dict[int, Dict]] = {m: {} for m in models}
    missing: List[str] = []
    for m in models:
        for f in range(k):
            run = f"{MODEL_PREFIX[m]}_{tag}_aug2_aligned_{args.ktag}_f{f}"
            data_dir = data_root / f"random_upper_only_{args.ktag}_f{f}_subseed42_{suf}"
            r = load_run(infer_root, run, data_dir) if data_dir.exists() else None
            if r is None:
                missing.append(f"{m} fold {f}: falta {infer_root / run / 'summary.json'} o {data_dir}")
            else:
                runs[m][f] = r

    notes: List[str] = []
    # --- verificaciones de integridad -----------------------------------------------------------
    for m in models:
        for f, r in runs[m].items():
            for key in CASE_METRICS:
                a, b = r["fold_means"][key], r["json_means"][key]
                if b == b and a == a and abs(a - b) > 1e-6:
                    notes.append(f"ADVERTENCIA {m} fold {f}: media por muestra de {key} ({a:.6f}) != summary.json ({b:.6f})")
    ref_sets: Dict[int, set] = {}
    for m in models:
        for f, r in runs[m].items():
            s = set(r["test_names"])
            if f in ref_sets and ref_sets[f] != s:
                notes.append(f"ADVERTENCIA: el test del fold {f} NO es el mismo en {m} que en otro modelo")
            ref_sets.setdefault(f, s)
    seen: Dict[str, int] = {}
    for f, s in ref_sets.items():
        for nme in s:
            seen[nme] = seen.get(nme, 0) + 1
    dups = sorted(n for n, c in seen.items() if c > 1)
    if dups:
        notes.append(f"ADVERTENCIA: {len(dups)} casos aparecen como test en más de un fold (p. ej. {dups[:3]}): --ensure_coverage movió muestras")
    if args.assignment:
        with open(args.assignment, newline="", encoding="utf-8") as fh:
            asg = {r["sample_name"]: int(r["test_fold"]) for r in csv.DictReader(fh)}
        for f, s in ref_sets.items():
            exp = {n for n, t in asg.items() if t == f}
            if s != exp:
                notes.append(f"ADVERTENCIA fold {f}: el test del dataset difiere de la asignación (faltan {len(exp - s)}, sobran {len(s - exp)})")
    complete_folds = sorted(set.intersection(*[set(runs[m]) for m in models])) if all(runs[m] for m in models) else []
    all_complete = len(complete_folds) == k
    n_cases = len(seen)

    # --- tablas ---------------------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    per_fold_rows = []
    for m in models:
        for f in sorted(runs[m]):
            r = runs[m][f]
            per_fold_rows.append({"modelo": m, "bg": args.bg, "fold": f, "n_total": r["n_total"], "n_valid": r["n_valid"],
                                  **{key: r["fold_means"][key] for key in CASE_METRICS}, **r["std"]})
    cols = ["modelo", "bg", "fold", "n_total", "n_valid"] + list(FOLD_METRICS)
    with (out_dir / "kfold_por_fold.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(per_fold_rows)

    summary_rows = []
    pooled: Dict[str, Dict[str, np.ndarray]] = {}
    names_by_model: Dict[str, List[str]] = {}
    for m in models:
        names = sorted({n for r in runs[m].values() for n in r["cases"]})
        names_by_model[m] = names
        merged_cases = {n: c for r in runs[m].values() for n, c in r["cases"].items()}
        pooled[m] = {key: np.array([merged_cases[n][key] for n in names]) for key in CASE_METRICS}
        row = {"modelo": m, "bg": args.bg, "folds": len(runs[m]), "n_casos": len(names)}
        for key in FOLD_METRICS:
            vals = np.array([per_fold_rows_i[key] for per_fold_rows_i in per_fold_rows if per_fold_rows_i["modelo"] == m], float)
            row[f"{key}_media_folds"] = float(vals.mean()) if len(vals) else float("nan")
            row[f"{key}_sd_folds"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        for key in CASE_METRICS:
            v = pooled[m][key]
            lo, hi = boot_ci(v, args.n_boot, args.boot_seed) if len(v) > 1 else (float("nan"), float("nan"))
            row[f"{key}_media_casos"], row[f"{key}_ic95_lo"], row[f"{key}_ic95_hi"] = float(v.mean()) if len(v) else float("nan"), lo, hi
        summary_rows.append(row)
    with (out_dir / "kfold_resumen_modelos.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    pair_rows = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            fa, fb = sorted(set(runs[a]) & set(runs[b])), None
            common_names = sorted(set(names_by_model[a]) & set(names_by_model[b]))
            for key in PAIR_METRICS:
                d_fold = np.array([runs[a][f]["fold_means"][key] - runs[b][f]["fold_means"][key] for f in fa])
                wins, losses = int((d_fold > 0).sum()), int((d_fold < 0).sum())
                ca = {n: c for r in runs[a].values() for n, c in r["cases"].items()}
                cb = {n: c for r in runs[b].values() for n, c in r["cases"].items()}
                d_case = np.array([ca[n][key] - cb[n][key] for n in common_names])
                if len(d_case) > 1:
                    rng = np.random.RandomState(args.boot_seed)
                    bm = d_case[rng.randint(0, len(d_case), size=(args.n_boot, len(d_case)))].mean(axis=1)
                    lo, hi, p_le0 = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5)), float((bm <= 0).mean())
                else:
                    lo = hi = p_le0 = float("nan")
                pair_rows.append({"A": a, "B": b, "bg": args.bg, "metrica": key, "folds": len(fa),
                                  "dif_media_folds": float(d_fold.mean()) if len(d_fold) else float("nan"),
                                  "dif_sd_folds": float(d_fold.std(ddof=1)) if len(d_fold) > 1 else float("nan"),
                                  "folds_A_gana": wins, "folds_B_gana": losses, "p_signo_exacto": sign_test_p(wins, losses),
                                  "n_casos": len(d_case), "dif_media_casos": float(d_case.mean()) if len(d_case) else float("nan"),
                                  "dif_ic95_lo": lo, "dif_ic95_hi": hi, "P_dif_menor_igual_0": p_le0})
    if pair_rows:
        with (out_dir / "kfold_pares.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pair_rows[0].keys()))
            w.writeheader()
            w.writerows(pair_rows)
    all_names = sorted({n for m in models for n in names_by_model[m]})
    with (out_dir / "kfold_por_caso.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_name"] + [f"{m}_{key}" for m in models for key in ("f1_macro", "f1_macro_withbg")])
        look = {m: {n: i for i, n in enumerate(names_by_model[m])} for m in models}
        for n in all_names:
            rowv = [n]
            for m in models:
                i = look[m].get(n)
                for key in ("f1_macro", "f1_macro_withbg"):
                    rowv.append("" if i is None else f"{pooled[m][key][i]:.6f}")
            w.writerow(rowv)

    # --- informe en Markdown --------------------------------------------------------------------
    L: List[str] = []
    L.append(f"# k-fold por paciente: resumen ({args.ktag}, fondo {args.bg}, k={k})")
    L.append("")
    L.append(f"- Folds por modelo encontrados: " + ", ".join(f"{MODEL_LABEL[m]} {len(runs[m])}/{k}" for m in models))
    L.append(f"- Casos distintos con test (según los index): {n_cases}" + ("" if all_complete else "  (**incompleto**: faltan corridas)"))
    L.append(f"- Cada caso es test exactamente una vez: {'sí' if (all_complete and not dups and n_cases and all(c == 1 for c in seen.values())) else 'NO VERIFICADO / NO'}")
    for s in notes + missing:
        L.append(f"- {s}")
    L.append("")
    L.append("## Por modelo (media ± sd entre folds; entre corchetes el IC95 bootstrap de la media sobre casos)")
    L.append("")
    L.append("| Modelo | Tesis F1 | Estricta F1 (con fondo) | d21 F1 | IoU tesis | OA | mIoU todas | mIoU dientes con FP de fondo |")
    L.append("|---|---|---|---|---|---|---|---|")
    for row in summary_rows:
        m = row["modelo"]
        def cell(key, ci=False):
            s = f"{fmt(row[f'{key}_media_folds'])} ± {fmt(row[f'{key}_sd_folds'])}"
            if ci:
                s += f" [{fmt(row[f'{key}_ic95_lo'])}, {fmt(row[f'{key}_ic95_hi'])}]"
            return s
        L.append(f"| {MODEL_LABEL[m]} | {cell('f1_macro', True)} | {cell('f1_macro_withbg', True)} | {cell('d21_f1')} | {cell('iou_macro')} | "
                 f"{cell('oa_all')} | {cell('miou_all_classes')} | {cell('miou_teeth_withbg')} |")
    L.append("")
    L.append("## Pares (A − B)")
    L.append("")
    L.append("| A | B | Métrica | Dif. media entre folds ± sd | Folds A/B | p signo exacto | Dif. media por caso [IC95 pareado] | P(dif ≤ 0) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for p in pair_rows:
        L.append(f"| {MODEL_LABEL[p['A']]} | {MODEL_LABEL[p['B']]} | {p['metrica']} | {p['dif_media_folds']:+.4f} ± {fmt(p['dif_sd_folds'])} | "
                 f"{p['folds_A_gana']}/{p['folds_B_gana']} | {fmt(p['p_signo_exacto'], 3)} | {p['dif_media_casos']:+.4f} "
                 f"[{p['dif_ic95_lo']:+.4f}, {p['dif_ic95_hi']:+.4f}] | {fmt(p['P_dif_menor_igual_0'], 3)} |")
    L.append("")
    L.append("Lectura: con k=5 el p exacto del signo no baja de 0.0625; los IC por caso ignoran la varianza de entrenamiento y la "
             "dependencia entre folds. Describen, no prueban.")
    (out_dir / "KFOLD_RESUMEN.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n[OK] escrito en {out_dir}")
    return 0 if all_complete and not notes else 2


if __name__ == "__main__":
    sys.exit(main())
