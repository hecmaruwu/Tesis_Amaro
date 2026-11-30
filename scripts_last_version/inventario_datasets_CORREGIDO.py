#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
inventario_datasets.py - revisa EN DISCO que datasets de la matriz de experimentos existen
y escribe un reporte de los que faltan (txt + pdf).

Matriz: N {8192, 12000} x muestreo {random, fps} x fondo {cap08, natural} x aug {aug, noaug}
        x semilla de split {1, 7, 21, 42, 100}   (= 80 datasets)

Uso (desde ~/Tesis_Amaro):
  python scripts_last_version/inventario_datasets.py --root data/Teeth_3ds/fixed_split \
      --out_prefix ~/reporte_datasets_faltantes
Genera <out_prefix>.txt y <out_prefix>.pdf (el pdf solo si reportlab esta disponible).
Un dataset "existe" si su carpeta tiene X_train.npz, X_val.npz y X_test.npz.
"""
import argparse
import os
from pathlib import Path

SEEDS = [1, 7, 21, 42, 100]
NS = [8192, 12000]
METHODS = ["random", "fps"]
BGS = ["cap08", "natural"]
AUGS = ["aug", "noaug"]


def names(N, method, aug, bg, S):
    """Nombres aceptados (el primero es el nombre canonico a construir)."""
    suf_bg = "" if bg == "cap08" else "_NATURAL"
    if method == "random" and aug == "aug":
        canon = f"random_upper_only_splitseed{S}_subseed42_aug2_ALIGNED{suf_bg}"
        legacy = []
        if S == 42:
            legacy = [f"random_upper_only_seed42_aug2_ALIGNED{suf_bg}"]
    elif method == "random" and aug == "noaug":
        canon = f"random_upper_only_splitseed{S}_subseed42_noaug{suf_bg}"
        legacy = []
        # CORREGIDO 28-nov: `upper_only_splitseed{S}_subseed42` NO es "sin aug": las corridas multi-split tardaron
        # lo mismo que las de aug x2 (train = 2280), asi que no cuenta como random cap 0.8 sin aug.
        if N == 8192 and bg == "cap08" and S == 42:
            legacy = ["random_upper_only_seed42_noaug"]
        if N == 8192 and bg == "natural" and S == 42:
            legacy = ["random_upper_only_seed42_NATURAL_noaug"]
    elif method == "fps" and aug == "aug":
        canon = f"fps_upper_only_splitseed{S}_subseed42_aug2{suf_bg}"
        legacy = []
        if N == 8192 and bg == "cap08":
            legacy = [f"fps_multiseed_splitseed{S}_subseed42_aug2_v1"]
            if S == 42:
                legacy.append("fps_upper_only_seed42_aug2")
    else:  # fps noaug
        canon = f"fps_upper_only_splitseed{S}_subseed42_noaug{suf_bg}"
        legacy = []
        if N == 8192 and bg == "cap08" and S == 42:
            legacy = ["fps_upper_only_seed42_noaug_safe_resume"]
    return [canon] + legacy


def complete(d: Path):
    return all((d / f"X_{s}.npz").is_file() for s in ("train", "val", "test"))


def build_matrix(exists_fn):
    rows = []
    for N in NS:
        for method in METHODS:
            for bg in BGS:
                for aug in AUGS:
                    for S in SEEDS:
                        cand = names(N, method, aug, bg, S)
                        found = next((c for c in cand if exists_fn(N, c)), None)
                        rows.append(dict(N=N, method=method, bg=bg, aug=aug, S=S,
                                         canon=cand[0], found=found))
    return rows


def summarize(rows):
    lines = []
    total = len(rows)
    ok = sum(1 for r in rows if r["found"])
    lines.append(f"Datasets existentes: {ok} de {total}  | faltan {total - ok}")
    lines.append("")
    lines.append("RESUMEN POR CONFIGURACION (semillas de split que faltan)")
    lines.append("-" * 78)
    lines.append(f"{'N':>6} {'muestreo':8} {'fondo':8} {'aug':6} | existen | faltan (semillas)")
    cfgs = {}
    for r in rows:
        cfgs.setdefault((r["N"], r["method"], r["bg"], r["aug"]), []).append(r)
    for (N, m, bg, a), rs in cfgs.items():
        miss = [str(r["S"]) for r in rs if not r["found"]]
        have = len(rs) - len(miss)
        lines.append(f"{N:>6} {m:8} {bg:8} {a:6} | {have}/{len(rs)}    | {', '.join(miss) if miss else '-'}")
    lines.append("")
    lines.append("DETALLE DE LO QUE FALTA (nombre canonico a construir)")
    lines.append("-" * 78)
    for r in rows:
        if not r["found"]:
            lines.append(f"N={r['N']:<5} {r['method']:6} {r['bg']:7} {r['aug']:5} split{r['S']:<3} -> {r['canon']}")
    return lines, ok, total


def write_pdf(path, title, lines):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
    except Exception as e:
        print(f"[pdf] reportlab no disponible ({e}); solo txt")
        return False
    font = "Courier"
    for cand in ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]:
        if os.path.exists(cand):
            pdfmetrics.registerFont(TTFont("DVMono", cand)); font = "DVMono"
    c = canvas.Canvas(str(path), pagesize=A4)
    W, H = A4
    y = H - 40
    c.setFont(font, 11); c.drawString(30, y, title); y -= 20
    c.setFont(font, 7.5)
    for ln in lines:
        if y < 35:
            c.showPage(); c.setFont(font, 7.5); y = H - 35
        c.drawString(30, y, ln[:135]); y -= 9.5
    c.save()
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Teeth_3ds/fixed_split")
    ap.add_argument("--out_prefix", default=str(Path.home() / "reporte_datasets_faltantes"))
    args = ap.parse_args()
    root = Path(args.root)

    def exists_fn(N, name):
        return complete(root / str(N) / name)

    rows = build_matrix(exists_fn)
    lines, ok, total = summarize(rows)
    header = f"Inventario de datasets (verificado en disco: {root})"
    txt = "\n".join([header, ""] + lines) + "\n"
    out = Path(args.out_prefix)
    out.with_suffix(".txt").write_text(txt, encoding="utf-8")
    pdf_ok = write_pdf(out.with_suffix(".pdf"), header, lines)
    print(txt)
    print(f"[OK] {out.with_suffix('.txt')}" + (f" y {out.with_suffix('.pdf')}" if pdf_ok else ""))


if __name__ == "__main__":
    main()
