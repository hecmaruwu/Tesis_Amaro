#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_curves.py (sin torch) -- compara corridas: curvas de validación superpuestas, panel train/val por modelo y
tabla final (mejor época, métricas de val y de test).

  python compare_curves.py --runs PointNet=outputs/pointnet/x PN++=outputs/pointnetpp/x DGCNN=outputs/dgcnn/x \
         TF=outputs/pointnettransformer/x --out_dir outputs/comparacion --metrics d21_f1,f1_macro,iou_macro,loss

Lee history.json (o metrics_epoch.csv). Aviso: en corridas hechas con los scripts antiguos las métricas de cada época
estaban promediadas POR LOTE (dependían del batch_size: 16/8/8/4), así que la comparación entre modelos solo es limpia
con corridas hechas con los scripts definitivos; se marca con «legado» en la tabla.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dental_history as dh  # noqa: E402
import dental_plots as dp  # noqa: E402

TEST_KEYS = ["f1_macro", "iou_macro", "d21_f1", "d21_iou", "d21_acc", "acc_no_bg", "n_valid_samples", "best_epoch"]


def parse_runs(items):
    out = []
    for it in items:
        if "=" in it:
            n, p = it.split("=", 1)
        else:
            n, p = Path(it).name, it
        out.append((n, Path(p)))
    return out


def run_info(path: Path):
    h = dh.load_history(path)
    legacy = not any(k.startswith("train_eval_") for k in h)
    new_style = (path / "run_meta.json").exists() and "scripts_definitivos" in (json.loads((path / "run_meta.json").read_text()).get("script", ""))
    test = {}
    for f in ("test_metrics_filtered.json", "test_metrics.json"):
        if (path / f).exists():
            test = json.loads((path / f).read_text()); break
    return h, test, not new_style


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="nombre=carpeta ...")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--metrics", default="d21_f1,f1_macro,iou_macro,d21_iou,loss")
    ap.add_argument("--select_metric", default="d21_f1")
    a = ap.parse_args(argv)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    runs = parse_runs(a.runs)
    info = {n: run_info(p) for n, p in runs}
    metrics = [m.strip() for m in a.metrics.split(",") if m.strip()]
    best = {}
    for n, (h, _, _) in info.items():
        v = h.get(f"val_{a.select_metric}", [])
        best[n] = (int(max(range(len(v)), key=lambda i: v[i])) + 1) if v else None
    made = []
    for m in metrics:
        curves = {n: h[f"val_{m}"] for n, (h, _, _) in info.items() if f"val_{m}" in h}
        if curves:
            p = out / f"overlay_val_{m}.png"
            dp.plot_models_overlay(m, curves, p, best={n: best[n] for n in curves}); made.append(p)
        for n, (h, _, _) in info.items():
            if f"train_{m}" in h and f"val_{m}" in h:
                p = out / "per_model" / f"{n.replace(chr(47), chr(95))}_{m}.png"
                p.parent.mkdir(exist_ok=True)
                dp.plot_curves(m, h[f"train_{m}"], h[f"val_{m}"], p, best_epoch=best[n], y_train_eval=h.get(f"train_eval_{m}"),
                               title=f"{n}: {m}")
                made.append(p)
    rows = []
    for n, (h, test, legacy) in info.items():
        r = {"run": n, "epochs": len(h.get("val_loss", [])), "best_epoch_by_" + a.select_metric: best[n], "scripts": "legado" if legacy else "definitivo"}
        for m in metrics:
            v = h.get(f"val_{m}")
            if v and best[n]:
                r[f"val_{m}@best"] = round(float(v[best[n] - 1]), 5)
        for k in TEST_KEYS:
            if k in test:
                r[f"test_{k}"] = round(float(test[k]), 5) if isinstance(test[k], (int, float)) else test[k]
        rows.append(r)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    note = ""
    if any(r["scripts"] == "legado" for r in rows):
        note = ("\n\n> «legado»: métricas por época promediadas por lote con el batch_size de cada modelo; no son estrictamente "
                "comparables entre arquitecturas. Los valores de TEST filtrado (batch 1) sí lo son.\n")
    (out / "comparison.md").write_text("\n".join(md) + note, encoding="utf-8")
    print("\n".join(md)); print(f"[OK] {len(made)} figuras + comparison.csv/.md en {out}")
    return rows


if __name__ == "__main__":
    main()
