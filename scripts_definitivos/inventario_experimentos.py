#!/usr/bin/env python3
"""
inventario_experimentos.py — SOLO LECTURA.

Responde, con evidencia del disco y no de memoria:
  1) QUÉ SCRIPT entrenó cada corrida y con QUÉ DATASET   (outputs/**/run_meta.json)
  2) QUÉ HAY en cada dataset fixed_split (tamaños, trazabilidad, meta.json, fecha, enlaces simbólicos),
     si dos datasets son BYTE A BYTE IDÉNTICOS (CRC del zip, no recalcula nada) y si sus copias
     aumentadas están ALINEADAS con las etiquetas (auditoría de coherencia punto-etiqueta).
  3) Cruza ambas cosas: qué corridas usaron un dataset DESALINEADO.

No escribe nada dentro de los datasets ni de outputs/ (rechaza un --out_dir que quede dentro de ellos).
Escribe en --out_dir: corridas.csv, datasets.csv, inventario.md.

Uso (desde ~/Tesis_Amaro):
  PYTHONPATH=~/np1264 OMP_NUM_THREADS=1 nice -n 19 python scripts_definitivos/inventario_experimentos.py \
      --history ~/.bash_history
  # solo las corridas (rápido):          --no_audit
  # un solo dataset o grupo de datasets: --dataset_glob "random_upper_only_seed42*"
"""
import argparse
import csv
import fnmatch
import json
import re
import sys
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dental_audit as da  # noqa: E402

SPLITS = ("train", "val", "test")

# Lo que dice TU documentación (datasets_y_pipelines_tesis_amaro.md, build_datasets_matriz.sh, notas) sobre quién
# construyó cada dataset. Es documentación, no una prueba: la columna 'alineacion' (medida) manda.
V3 = "augmentation_and_split_paperlike_v3.py"
V3_OLD = "augmentation_and_split_paperlike_v3.py (versión ANTIGUA de scripts_v3/ o scripts_finales_verdaderos/, md5 37ee1a3c…, escribe meta con la clave `cap_bg`)"
V3_NEW = "augmentation_and_split_paperlike_v3.py (de scripts_last_version/, md5 2735d379…, escribe meta con `cap_bg_input` y `cap_bg_frac_used`)"
SR = "augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py"
KNOWN = [
    ("fps_upper_only_seed42_aug2", f"{SR} --sampling_method fps --cap_bg 0.8 --seed 42 --use_augmentation --augment_times 2 --ensure_coverage --use_safe_resume", "documentado (md pipelines)"),
    ("fps_upper_only_seed42_noaug_safe_resume", f"{SR} --sampling_method fps --cap_bg 0.8 --seed 42 --ensure_coverage --use_safe_resume", "documentado (md pipelines)"),
    ("random_upper_only_seed42_aug2_ALIGNED_NATURAL", f"{SR} --sampling_method random (sin --cap_bg) --use_augmentation --augment_times 2 --ensure_coverage --use_safe_resume", "notas sec. 9 / run_aug_corregida.sh"),
    ("random_upper_only_seed42_aug2_ALIGNED", f"{SR} --sampling_method random --cap_bg 0.8 --use_augmentation --augment_times 2 --ensure_coverage --use_safe_resume", "notas sec. 9 / run_aug_corregida.sh"),
    ("random_upper_only_seed42_aug2", f"{SR} --sampling_method random --cap_bg 0.8 --seed 42 --use_augmentation --augment_times 2 --ensure_coverage --use_safe_resume", "medido: misma huella (CRC) que _ALIGNED; el md pipelines decía v3 y es incorrecto"),
    ("random_upper_only_seed42_noaug", f"{V3} --cap_bg 0.8 --seed 42 --ensure_coverage", "documentado (md pipelines)"),
    ("random_upper_only_seed42_NATURAL_noaug", "construir_dataset_sin_control.py --N 8192 --seed 42", "notas 6.2"),
    ("random_upper_only_splitseed*_subseed42_aug2_ALIGNED*", f"build_datasets_matriz.sh -> {SR} --sampling_method random --use_augmentation --augment_times 2", "build_datasets_matriz.sh"),
    ("random_upper_only_splitseed*_subseed42_noaug*", f"build_datasets_matriz.sh -> {SR} --sampling_method random", "build_datasets_matriz.sh"),
    ("fps_upper_only_splitseed*_subseed42_*", f"build_datasets_matriz.sh -> {SR} --sampling_method fps", "build_datasets_matriz.sh"),
    ("fps_multiseed_splitseed*_subseed42_aug2_v1", f"{SR} --sampling_method fps --cap_bg 0.8 --augment_times 2 (multi-split)", "nombre antiguo (matriz)"),
    ("upper_only_splitseed*_subseed42", f"{V3_NEW} --N 8192 --cap_bg 0.8 --seed 42 --ensure_coverage --use_augmentation --augment_times 2 (bucle sobre particiones; --dataset_dir sin registrar)", "confirmado por meta.json (cap_bg_input=0.8, ensure_coverage) + firma de claves: comando casi completo"),
    ("upper_only_seed*", f"{V3_NEW} --N 8192 --cap_bg 0.8 --seed S --ensure_coverage --use_augmentation --augment_times 2 (bucle sobre semillas; --dataset_dir sin registrar)", "confirmado por meta.json (cap_bg_input=0.8, ensure_coverage) + firma de claves: comando casi completo"),
    ("upper_only_surf_global_excl_wisdom_seed42_aug2", f"{V3_OLD} --N 8192 --cap_bg 0.8 --seed 42 --ensure_coverage --use_augmentation --augment_times 2 (--dataset_dir sin registrar)", "firma de meta.json (clave `cap_bg`) coincide con el v3 antiguo; los datos de A no muestran su recorte de coordenadas (ver geometria_aug): versión exacta sin confirmar"),
    ("upper_only_surf_global_excl_wisdom_seed42", f"{V3_NEW} --N 8192 --cap_bg 0.8 --seed 42 --ensure_coverage (sin aumentación; --dataset_dir sin registrar)", "confirmado por meta.json (cap_bg_input=0.8, augment_times=1 = valor por defecto)"),
    ("random_upper_only_seed42_noaug", f"{V3} --cap_bg 0.8 --seed 42 --ensure_coverage", "documentado (md pipelines)"),
    ("random_upper_only_seed42_NATURAL_noaug", "construir_dataset_sin_control.py --N 8192 --seed 42", "notas 6.2"),
    ("random_upper_only_splitseed*_subseed42_aug2_ALIGNED*", f"build_datasets_matriz.sh -> {SR} --sampling_method random --use_augmentation --augment_times 2", "build_datasets_matriz.sh"),
    ("random_upper_only_splitseed*_subseed42_noaug*", f"build_datasets_matriz.sh -> {SR} --sampling_method random", "build_datasets_matriz.sh"),
    ("fps_upper_only_splitseed*_subseed42_*", f"build_datasets_matriz.sh -> {SR} --sampling_method fps", "build_datasets_matriz.sh"),
    ("fps_multiseed_splitseed*_subseed42_aug2_v1", f"{SR} --sampling_method fps --cap_bg 0.8 --augment_times 2 (multi-split)", "nombre antiguo (matriz)"),
    ("upper_only_splitseed*_subseed42", f"{V3} (v3 ORIGINAL) --use_augmentation --augment_times 2 --seed 42, en bucle sobre semillas de partición (comando exacto sin registrar)", "inferido por meta.json (sin sampling_method/coverage_moves) y fechas: VERIFICAR"),
    ("upper_only_seed*", f"{V3} (v3 ORIGINAL) --use_augmentation --augment_times 2, en bucle sobre semillas (comando exacto sin registrar)", "inferido por meta.json (sin sampling_method/coverage_moves) y fechas: VERIFICAR"),
    ("upper_only_surf_global_excl_wisdom_seed42_aug2", f"{V3} (v3 ORIGINAL) --cap_bg 0.8 --seed 42 --use_augmentation --augment_times 2 (comando exacto sin registrar)", "inferido por meta.json (cap_bg/augment_times/seed/N, sin sampling_method) y fecha: VERIFICAR"),
    ("upper_only_surf_global_excl_wisdom_seed42", f"{V3} (v3 ORIGINAL) sin aumentación, --seed 42 (comando exacto sin registrar)", "inferido por meta.json y fecha: VERIFICAR"),
]


# ---------------------------------------------------------------------------------------------------------------
def known_builder(name):
    for pat, cmd, src in KNOWN:
        if fnmatch.fnmatch(name, pat):
            return cmd, src
    return "", "sin documentar"


def npz_info(path, key):
    """(shape, crc, tamaño) de un .npz SIN descomprimirlo: se lee solo la cabecera del .npy y el CRC del zip."""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(f"{key}.npy")
        with zf.open(info) as fh:
            ver = np.lib.format.read_magic(fh)
            if ver == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(fh)
            elif ver == (2, 0):
                shape, _, _ = np.lib.format.read_array_header_2_0(fh)
            else:
                raise ValueError(f"{path}: versión npy {ver} no soportada")
        return tuple(shape), info.CRC, info.file_size


def load_npz(path, key):
    with np.load(path) as d:
        return d[key]


def read_json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def under(child: Path, parent: Path):
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------------------------------------------
_PY_CMD = re.compile(r"python3?\s+(?:-[\w-]+\s+)*([\w\-./~$]+\.py)")
_ANY_PY = re.compile(r"([\w\-./]+\.py)")


def _history_writes_to(line, run_name):
    """True solo si la línea manda la SALIDA a la carpeta de la corrida (--out_dir/--output_dir/--save_dir/OUT_DIR=...)
    y el nombre aparece como componente completo de la ruta. Mencionar el nombre en --data_dir/--ckpt NO cuenta."""
    pat = r"(?:--out_dir|--output_dir|--save_dir|\bOUT_DIR|\bOUTDIR)\s*[= ]\s*[\"']?[^\s\"']*(?<![\w.\-])" + re.escape(run_name) + r"(?![\w.\-])"
    return re.search(pat, line) is not None


def guess_script_from_history(lines, run_name):
    """Último comando del historial que ESCRIBE en la carpeta de la corrida y llama a un .py (aprox.).
    El .py se busca en la misma línea o en las anteriores solo mientras estas terminen en '\\' (comando partido)."""
    hit = ""
    if not run_name:
        return hit
    for i, ln in enumerate(lines):
        if not _history_writes_to(ln, run_name):
            continue
        j = i
        for _ in range(13):
            m = _PY_CMD.search(lines[j]) or _ANY_PY.search(lines[j])
            if m:
                hit = Path(m.group(1)).name
                break
            if j > 0 and lines[j - 1].rstrip().endswith("\\"):
                j -= 1
            else:
                break
    return hit


def scan_runs(outputs_dir: Path, history_lines):
    rows = []
    for p in sorted(outputs_dir.glob("**/run_meta.json")):
        m = read_json(p)
        if not isinstance(m, dict):
            print(f"[AVISO] run_meta ilegible, se omite: {p}")
            continue
        rel = p.parent.relative_to(outputs_dir)
        parts = rel.parts
        dd = str(m.get("data_dir", "") or "").rstrip("/")
        ds = Path(dd).name if dd else ""
        n = Path(dd).parent.name if dd else ""
        n = n if n.isdigit() else ("UFRN" if ds.startswith("finetune") else "")
        scr = m.get("script_name") or m.get("script") or ""
        scr_src = "run_meta" if scr else ""
        if not scr and history_lines:
            g = guess_script_from_history(history_lines, p.parent.name)
            if g:
                scr, scr_src = g, "historial (aprox.)"
        t = read_json(p.parent / "test_metrics_filtered.json") or {}
        rows.append({
            "family": parts[0] if parts else "", "group": parts[1] if len(parts) > 1 else "", "run": str(rel),
            "script": scr or "(no registrado)", "script_source": scr_src or "-",
            "N": n, "dataset": ds, "epochs": m.get("epochs", ""), "batch": m.get("batch_size", ""), "lr": m.get("lr", ""),
            "bg_weight": m.get("bg_weight", ""), "amp": m.get("use_amp", ""), "seed": m.get("seed", ""),
            "best_epoch": m.get("best_epoch", ""),
            "f1_macro": _r(t.get("f1_macro")), "iou_macro": _r(t.get("iou_macro")), "d21_f1": _r(t.get("d21_f1")),
            "n_valid": t.get("n_valid_samples", ""),
        })
    return rows


def _r(x):
    return round(float(x), 4) if isinstance(x, (int, float)) else ""


# ---------------------------------------------------------------------------------------------------------------
def infer_aug(name, n_tr, n_va):
    if n_va > 0 and n_tr % (8 * n_va) == 0:           # reparto 80/10/10: n_train original = 8 x n_val
        return n_tr // (8 * n_va) - 1
    if "noaug" in name:
        return 0
    return None


def inspect_dataset(d, n_dir, used, do_audit, check_rows, audit_cache):
    row = {"N_dir": n_dir.name, "dataset": d.name, "symlink_to": str(d.resolve()) if d.is_symlink() else ""}
    shp = {s: npz_info(d / f"X_{s}.npz", "X") for s in SPLITS}
    yshp = {s: npz_info(d / f"Y_{s}.npz", "Y") for s in SPLITS}
    for s in SPLITS:
        if len(shp[s][0]) != 3 or len(yshp[s][0]) != 2:
            raise ValueError(f"forma inesperada en {s}: X{shp[s][0]} Y{yshp[s][0]} (se esperaba X[n,N,3] e Y[n,N])")
    n_tr, n_va, n_te = (shp[s][0][0] for s in SPLITS)
    row.update({"n_train": n_tr, "n_val": n_va, "n_test": n_te, "n_points": shp["train"][0][1],
                "xy_consistent": all(shp[s][0][0] == yshp[s][0][0] and shp[s][0][1] == yshp[s][0][1] for s in SPLITS)})
    aug = infer_aug(d.name, n_tr, n_va)
    row["augment_times"] = "" if aug is None else aug
    row["fingerprint"] = "-".join(f"{shp[s][1]:08x}" for s in SPLITS) + "/" + f"{yshp['train'][1]:08x}"
    if do_audit:                                   # fracción de fondo (clase 0) por muestra: distingue cap_bg 0.8 de "natural" con datos
        bkey = ("bg", yshp["train"][1])
        if bkey not in audit_cache:
            frac = (load_npz(d / "Y_train.npz", "Y") == 0).mean(axis=1)
            audit_cache[bkey] = (round(float(frac.mean()), 3), round(float(frac.max()), 3))
        row["bg_media_train"], row["bg_max_train"] = audit_cache[bkey]
    row["index_train_csv"] = (d / "index_train.csv").exists()
    row["built_on"] = datetime.fromtimestamp((d / "X_train.npz").resolve().stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    meta = read_json(d / "artifacts" / "meta.json")
    if isinstance(meta, dict):
        keep = [k for k in ("sampling_method", "cap_bg", "cap_bg_input", "cap_bg_frac_used", "cap_bg_frac_resolved", "augment_times", "use_augmentation", "ensure_coverage", "seed", "N", "coverage_moves", "script", "mix_spec") if k in meta]
        row["meta_json"] = "; ".join(f"{k}={meta[k]}" for k in keep) or "presente (sin campos conocidos)"
        row["meta_claves"] = ",".join(meta.keys())      # firma del constructor: cada versión del script escribe claves distintas
    else:
        row["meta_json"] = "NO existe"
    cmd, src = known_builder(d.name)
    row["builder_documentado"], row["fuente_builder"] = cmd, src
    ruid = used.get((n_dir.name, d.name), [])
    row["n_corridas"] = len(ruid)
    row["familias"] = ",".join(sorted(set(ruid)))
    if not do_audit:
        row["alineacion"] = "no auditado"
    elif aug is None:
        row["alineacion"] = "n/a (no se pudo inferir augment_times)"
    elif aug == 0:
        row["alineacion"] = "sin aug (n/a)"
    else:
        fp = row["fingerprint"]
        if fp not in audit_cache:
            X = load_npz(d / "X_train.npz", "X")
            Y = load_npz(d / "Y_train.npz", "Y")
            n0 = X.shape[0] // (1 + aug)
            rng = [float(np.median(np.abs(X[g * n0:(g + 1) * n0]).max(axis=(1, 2)))) for g in range(1 + aug)]
            audit_cache[fp] = (da.audit_alignment(X, Y, [i // n0 for i in range(X.shape[0])], max_rows_per_group=check_rows), rng)
        rep, rng = audit_cache[fp]
        row["max_xyz_por_bloque"] = "/".join(f"{v:.3f}" for v in rng)      # mediana por muestra de max|coordenada|: orig / aug1 / aug2
        row["geometria_aug"] = ("COLAPSADA" if min(rng[1:]) < 0.2 * rng[0] else "OK") + f" (aug/orig = {min(rng[1:]) / max(rng[0], 1e-9):.2f}…{max(rng[1:]) / max(rng[0], 1e-9):.2f})"
        means = "/".join(f"{rep['groups'][g]['mean']:.3f}" for g in sorted(rep["groups"]))
        verdict = {"OK": "ALINEADO", "FAIL": "DESALINEADO"}.get(rep["verdict"], "n/a")
        row["alineacion"] = f"{verdict} ({means})"
    return row


def scan_datasets(fs_dir: Path, pattern, do_audit, check_rows, runs):
    used = {}
    for r in runs:
        used.setdefault((r["N"], r["dataset"]), []).append(r["family"])
    rows, audit_cache = [], {}
    for n_dir in sorted(p for p in fs_dir.iterdir() if p.is_dir()):
        for d in sorted(p for p in n_dir.iterdir() if p.is_dir()):
            if pattern and not fnmatch.fnmatch(d.name, pattern):
                continue
            if not ((d / "X_train.npz").exists() and (d / "X_val.npz").exists() and (d / "X_test.npz").exists()):
                continue
            try:
                rows.append(inspect_dataset(d, n_dir, used, do_audit, check_rows, audit_cache))
            except Exception as e:  # noqa: BLE001  (un dataset raro no debe tumbar el inventario)
                tb = traceback.extract_tb(e.__traceback__)[-1]
                rows.append({"N_dir": n_dir.name, "dataset": d.name, "symlink_to": str(d.resolve()) if d.is_symlink() else "",
                             "error": f"{type(e).__name__}: {e} (línea {tb.lineno}, {tb.name})"})
    groups = {}
    for r in rows:
        if r.get("fingerprint"):
            groups.setdefault(r["fingerprint"], []).append(f"{r['N_dir']}/{r['dataset']}")
    vt = {}
    for r in rows:
        if r.get("fingerprint"):
            _xt, xv, xs = r["fingerprint"].split("/")[0].split("-")
            vt.setdefault((xv, xs), []).append(r)
    for r in rows:
        g = groups.get(r.get("fingerprint"), [])
        r["identico_a"] = " | ".join(x for x in g if x != f"{r['N_dir']}/{r['dataset']}")
        if r.get("fingerprint"):                   # mismo X_val y X_test pero otro train: sus métricas se comparan punto a punto
            _xt, xv, xs = r["fingerprint"].split("/")[0].split("-")
            r["mismo_val_test_que"] = " | ".join(f"{o['N_dir']}/{o['dataset']}" for o in vt[(xv, xs)]
                                                  if o is not r and o["fingerprint"] != r["fingerprint"])
    return rows


# ---------------------------------------------------------------------------------------------------------------
def write_csv(path: Path, rows, cols=None):
    cols = cols or sorted({k for r in rows for k in r}, key=lambda k: [k2 for r in rows for k2 in r].index(k))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def md_table(rows, cols, headers=None):
    headers = headers or cols
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")).replace("|", "/").replace("\n", " ") for c in cols) + " |")
    return "\n".join(out)


def build_md(runs, dsets, args):
    L = [f"# Inventario de experimentos ({datetime.now().strftime('%Y-%m-%d %H:%M')})", "",
         f"- outputs: `{args.outputs_dir}` ({len(runs)} corridas con run_meta.json)", f"- fixed_split: `{args.fixed_split_dir}` ({len(dsets)} datasets completos)", ""]
    L += ["## 1. Datasets (alineación medida)", "",
          md_table(dsets, ["N_dir", "dataset", "n_train", "n_val", "augment_times", "alineacion", "geometria_aug", "bg_max_train", "index_train_csv", "meta_json", "built_on", "n_corridas", "familias"],
                   ["N", "dataset", "train", "val", "aug", "alineación (coherencia por bloque)", "geometría de las copias aug", "fondo máx/muestra", "index", "meta.json", "construido", "corridas", "modelos"]), ""]
    ident = [r for r in dsets if r.get("identico_a")]
    L += ["## 2. Datasets idénticos byte a byte (mismo contenido de X e Y)", ""]
    if ident:
        for r in ident:
            L.append(f"- `{r['N_dir']}/{r['dataset']}` == {r['identico_a']}" + (f"  (enlace simbólico a `{r['symlink_to']}`)" if r.get("symlink_to") else ""))
    else:
        L.append("- ninguno")
    same = [r for r in dsets if r.get("mismo_val_test_que")]
    L += ["", "## 2b. Datasets con el MISMO val y test (X idéntico) pero distinto train", "",
          "Solo entre estos las métricas de test se comparan sobre exactamente los mismos puntos. Si dos datasets NO aparecen "
          "juntos aquí, su X_val/X_test difieren (aunque sean los mismos pacientes, los puntos muestreados cambian).", ""]
    if same:
        for r in same:
            L.append(f"- `{r['N_dir']}/{r['dataset']}` comparte val+test con {r['mismo_val_test_que']}")
    else:
        L.append("- ninguno")
    L += ["", "## 3. Builder documentado vs medido", "",
          md_table(dsets, ["N_dir", "dataset", "builder_documentado", "fuente_builder", "alineacion"], ["N", "dataset", "comando documentado", "fuente", "alineación medida"]), ""]
    bad = {(r["N_dir"], r["dataset"]) for r in dsets if str(r.get("alineacion", "")).startswith("DESALINEADO")}
    badruns = [r for r in runs if (r["N"], r["dataset"]) in bad]
    L += [f"## 4. Corridas entrenadas con un dataset DESALINEADO ({len(badruns)})", ""]
    if badruns:
        agg = {}
        for r in badruns:
            agg.setdefault((r["family"], r["group"], r["script"], r["N"], r["dataset"]), 0)
            agg[(r["family"], r["group"], r["script"], r["N"], r["dataset"])] += 1
        L.append(md_table([dict(family=k[0], group=k[1], script=k[2], N=k[3], dataset=k[4], n=v) for k, v in agg.items()],
                          ["family", "group", "script", "N", "dataset", "n"], ["modelo (carpeta)", "grupo", "script", "N", "dataset", "corridas"]))
    else:
        L.append("- ninguna (o no se auditó)")
    agg = {}
    for r in runs:
        k = (r["family"], r["group"], r["script"], r["script_source"], r["N"], r["dataset"])
        agg[k] = agg.get(k, 0) + 1
    L += ["", "## 5. Corridas por modelo, grupo, script y dataset", "",
          md_table([dict(family=k[0], group=k[1], script=k[2], src=k[3], N=k[4], dataset=k[5], n=v) for k, v in agg.items()],
                   ["family", "group", "script", "src", "N", "dataset", "n"], ["modelo (carpeta)", "grupo", "script", "origen del dato", "N", "dataset", "corridas"]), ""]
    errs = [r for r in dsets if r.get("error")]
    L += [f"## 6a. Datasets que no se pudieron leer ({len(errs)})", ""]
    L += ([f"- `{r['N_dir']}/{r['dataset']}`: {r['error']}" for r in errs] if errs else ["- ninguno"])
    L += [""]
    nos = [r for r in runs if r["script"] == "(no registrado)"]
    L += [f"## 6. Corridas SIN script registrado ({len(nos)})", ""]
    L += (["Se puede intentar rescatar el script del historial con `--history ~/.bash_history`. Detalle en corridas.csv."] if nos else ["- ninguna"])
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Inventario de solo lectura: qué script y qué dataset usó cada corrida.")
    ap.add_argument("--root", default=".", help="raíz del proyecto (~/Tesis_Amaro)")
    ap.add_argument("--outputs_dir", default=None, help="por defecto <root>/outputs")
    ap.add_argument("--fixed_split_dir", default=None, help="por defecto <root>/data/Teeth_3ds/fixed_split")
    ap.add_argument("--out_dir", default=None, help="por defecto <root>/inventario_experimentos")
    ap.add_argument("--history", default=None, help="~/.bash_history: intenta rescatar el script de las corridas sin script_name")
    ap.add_argument("--dataset_glob", default=None, help="solo datasets cuyo nombre calce (fnmatch)")
    ap.add_argument("--no_audit", action="store_true", help="no auditar alineación (rápido)")
    ap.add_argument("--check_rows", type=int, default=32)
    a = ap.parse_args(argv)
    root = Path(a.root).expanduser().resolve()
    a.outputs_dir = Path(a.outputs_dir).expanduser().resolve() if a.outputs_dir else root / "outputs"
    a.fixed_split_dir = Path(a.fixed_split_dir).expanduser().resolve() if a.fixed_split_dir else root / "data" / "Teeth_3ds" / "fixed_split"
    out = Path(a.out_dir).expanduser().resolve() if a.out_dir else root / "inventario_experimentos"
    for prot in (a.outputs_dir, a.fixed_split_dir):
        if under(out, prot):
            raise SystemExit(f"--out_dir ({out}) no puede estar dentro de {prot}: esta herramienta no escribe ahí.")
    hist = []
    if a.history:
        hp = Path(a.history).expanduser()
        if hp.exists():
            hist = hp.read_text(errors="ignore").splitlines()
        else:
            print(f"[AVISO] no existe {hp}; se sigue sin historial")
    runs = scan_runs(a.outputs_dir, hist) if a.outputs_dir.exists() else []
    if not a.outputs_dir.exists():
        print(f"[AVISO] no existe {a.outputs_dir}")
    dsets = scan_datasets(a.fixed_split_dir, a.dataset_glob, not a.no_audit, a.check_rows, runs) if a.fixed_split_dir.exists() else []
    if not a.fixed_split_dir.exists():
        print(f"[AVISO] no existe {a.fixed_split_dir}")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "corridas.csv", runs)
    write_csv(out / "datasets.csv", dsets)
    (out / "inventario.md").write_text(build_md(runs, dsets, a), encoding="utf-8")
    print(f"[OK] {len(runs)} corridas, {len(dsets)} datasets -> {out}/ (corridas.csv, datasets.csv, inventario.md)")
    print("\nDATASETS (N | dataset | train | aug | alineación (bloque0/aug1/aug2) | corridas | idéntico a)")
    for r in dsets:
        print(f"  {r['N_dir']:>5} | {r['dataset']:<58} | {r.get('n_train', '?')!s:>5} | {r.get('augment_times', '?')!s:>2} | {r.get('alineacion', 'ERROR: ' + str(r.get('error', '?')))} | {r.get('n_corridas', 0)} | {r.get('identico_a', '')}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"\n[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
