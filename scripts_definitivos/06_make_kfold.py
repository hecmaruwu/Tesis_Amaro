#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_make_kfold.py  -- ETAPA 6 (propuesta 1-dic-2026): validación cruzada k-fold POR PACIENTE sobre el merged de 200k puntos.

Qué hace
  Toma un merged_* ya existente (X_{train,val,test}.npz, Y_*.npz, index_*.csv, artifacts/) -- por ejemplo el de la
  partición 42 --, junta sus 950 muestras, las agrupa (paciente; opcionalmente pares casi duplicados) y las reparte en
  k folds. Para cada fold i escribe un merged_* NUEVO con la misma estructura que deja 02_build_merged.py:
      test  = el fold i                       (cada muestra es test exactamente UNA vez en los k folds)
      val   = una selección fija de los grupos restantes (por defecto 10 % del total; 95 de 950)
      train = el resto                        (k=5 -> 665 / 95 / 190 ;  k=10 -> 760 / 95 / 95)
  Luego cada merged de fold pasa por EL MISMO constructor de la tesis (random, cap 0.8 o natural, aug x2 alineada,
  --ensure_coverage, --use_safe_resume) y se entrena con los mismos hiperparámetros: ver scripts_last_version/run_kfold.sh.

Garantías (todas verificadas por tests/test_kfold.py con datos sintéticos)
  * Un grupo (paciente, o pares casi duplicados indicados en --groups_csv) NUNCA queda repartido entre train/val/test.
  * Los k tests son disjuntos y su unión es todo el conjunto; en cada fold train/val/test son disjuntos.
  * Determinista: misma semilla y mismas entradas -> misma asignación (se imprime una huella SHA-1).
  * Cobertura de clases: en cada fold, TODAS las clases presentes en el conjunto aparecen en train, val y test.
    Así --ensure_coverage del constructor no mueve ninguna muestra y el test de cada fold queda tal cual se asignó.
    Si una semilla no cumple, se prueban semillas derivadas (hasta --max_tries) y queda registrado cuál se usó.
  * No sobrescribe NADA: si un destino ya existe, se detiene antes de escribir. Cada fold se escribe en una carpeta
    temporal oculta y se renombra al terminar (atómico).

Merged ANTIGUO (sin index_*.csv; lo hizo build_merged_pointcloud_dataset_surf_upper_only.py): primero
  python scripts_last_version/recuperar_nombres_casos.py --root <.../upper> --merged_dir <merged> --seed 42 --out_dir ~/trazabilidad_splitseed42
  (solo lectura; debe decir OK en train, val y test) y luego pasar --index_dir ~/trazabilidad_splitseed42 a este script.

Uso (solo CPU; escribe únicamente en --out_root):
  # 1) ver el plan sin escribir nada
  python 06_make_kfold.py --src_merged data/Teeth_3ds/merged_200000_safe_excl_wisdom_upper_only_splitseed42 \
      --index_dir ~/trazabilidad_splitseed42 --out_root data/Teeth_3ds --k 5 --seed 42 --dry_run
  # 2) solo la asignación (CSV + meta, sin arreglos)
  python 06_make_kfold.py ... --assignment_only
  # 3) los k merged de fold
  python 06_make_kfold.py ...
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dental_trace as dt  # noqa: E402

SPLITS = ("train", "val", "test")


# ------------------------------------------------------------------------------------------------
# Lectura del merged de origen
# ------------------------------------------------------------------------------------------------
def load_src_rows(src: Path, index_dir: Optional[Path] = None) -> List[Dict[str, str]]:
    """Lee los index_{train,val,test}.csv del merged de origen. Si el merged es ANTIGUO (lo hizo
    build_merged_pointcloud_dataset_surf_upper_only.py: solo X_*.npz, Y_*.npz y artifacts/, SIN index_*.csv), los índices se
    reconstruyen con scripts_last_version/recuperar_nombres_casos.py (solo lectura, verifica por huella) en otra carpeta y se
    indican con --index_dir."""
    rows: List[Dict[str, str]] = []
    idir = Path(index_dir) if index_dir else src
    for sp in SPLITS:
        p = dt.index_path(idir, sp)
        if not p.exists():
            raise SystemExit(
                f"[ERROR] falta {p}: el merged de origen debe tener index_{{train,val,test}}.csv.\n"
                f"  * Si el merged es de 02_build_merged.py, el índice ya debería estar en {src}.\n"
                f"  * Si es un merged ANTIGUO (sin index_*.csv; p. ej. ..._upper_only_splitseed42), reconstruya los nombres con\n"
                f"      python scripts_last_version/recuperar_nombres_casos.py --root <processed_struct/.../upper> --merged_dir {src} "
                f"--seed <semilla del merged> --out_dir ~/trazabilidad_<merged>\n"
                f"    (solo lectura; debe decir OK en la verificación de train, val y test) y luego pase --index_dir ~/trazabilidad_<merged>.")
        idx = dt.read_index(p)
        if idx and "row_i" not in idx[0]:
            print(f"[WARN] {p} no tiene row_i (merged antiguo con idx global): se asume que sus filas están en el MISMO orden que "
                  f"X_{sp}.npz. Compruébelo con 05_check_fixed_split.py o con un merged hecho por 02_build_merged.py si dudas.")
        for j, r in enumerate(idx):
            if "row_i" in r and str(r["row_i"]) != str(j):
                raise SystemExit(f"[ERROR] {p}: row_i no coincide con el orden de filas en la fila {j}")
            if not r.get("sample_name"):
                raise SystemExit(f"[ERROR] {p}: fila {j} sin sample_name")
            rows.append({**r, "source_split": sp, "source_row": str(j)})
    names = [r["sample_name"] for r in rows]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})[:5]
        raise SystemExit(f"[ERROR] sample_name repetido en el merged de origen (p. ej. {dup}); no se puede asignar por caso")
    return rows


def load_arrays(src: Path, rows: List[Dict[str, str]], want_x: bool) -> Tuple[Optional[np.ndarray], np.ndarray]:
    parts_x, parts_y = [], []
    for sp in SPLITS:
        n = sum(1 for r in rows if r["source_split"] == sp)
        Y = np.load(src / f"Y_{sp}.npz")["Y"]
        if Y.shape[0] != n:
            raise SystemExit(f"[ERROR] Y_{sp}.npz tiene {Y.shape[0]} filas pero index_{sp}.csv tiene {n}")
        parts_y.append(Y)
        if want_x:
            X = np.load(src / f"X_{sp}.npz")["X"]
            if X.shape[0] != n:
                raise SystemExit(f"[ERROR] X_{sp}.npz tiene {X.shape[0]} filas pero index_{sp}.csv tiene {n}")
            parts_x.append(X)
    Yall = np.concatenate(parts_y, axis=0)
    Xall = np.concatenate(parts_x, axis=0) if want_x else None
    return Xall, Yall


# ------------------------------------------------------------------------------------------------
# Grupos
# ------------------------------------------------------------------------------------------------
class _UF:
    def __init__(self):
        self.p: Dict[str, str] = {}

    def find(self, a: str) -> str:
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def derive_groups(rows: List[Dict[str, str]], patient_regex: Optional[str], groups_csv: Optional[Path],
                  allow_unknown: bool = False) -> None:
    """Rellena r['patient_id'] y r['group']. Un grupo = un paciente; --groups_csv (sample_name,group) une pacientes
    distintos que deben ir siempre juntos (p. ej. escaneos casi duplicados)."""
    rx = re.compile(patient_regex) if patient_regex else None
    for r in rows:
        pid = r.get("patient_id") or r["sample_name"]
        if rx is not None:
            m = rx.search(r["sample_name"])
            pid = m.group(1) if m else r["sample_name"]
        r["patient_id"] = pid
    uf = _UF()
    for r in rows:
        uf.find(r["patient_id"])
    if groups_csv is not None:
        by_name = {r["sample_name"]: r for r in rows}
        members: Dict[str, List[str]] = {}
        with Path(groups_csv).open(newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            if not rd.fieldnames or "sample_name" not in rd.fieldnames or "group" not in rd.fieldnames:
                raise SystemExit("[ERROR] --groups_csv necesita columnas sample_name,group")
            for rec in rd:
                nm, g = rec["sample_name"].strip(), rec["group"].strip()
                if nm not in by_name:
                    if allow_unknown:
                        continue
                    raise SystemExit(f"[ERROR] --groups_csv menciona '{nm}', que no está en el merged de origen "
                                     "(use --allow_unknown_groups si es intencional)")
                members.setdefault(g, []).append(by_name[nm]["patient_id"])
        for pids in members.values():
            for p in pids[1:]:
                uf.union(pids[0], p)
    for r in rows:
        r["group"] = uf.find(r["patient_id"])


# ------------------------------------------------------------------------------------------------
# Asignación a folds
# ------------------------------------------------------------------------------------------------
def assign_groups_to_folds(groups: Sequence[str], sizes: Dict[str, int], k: int, rng: np.random.RandomState) -> Dict[str, int]:
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda g: -sizes[g])          # estable: grupos grandes primero, empate -> orden barajado
    load = [0] * k
    fold_of: Dict[str, int] = {}
    for g in order:
        f = min(range(k), key=lambda i: (load[i], i))
        fold_of[g] = f
        load[f] += sizes[g]
    return fold_of


def pick_val_groups(cands: Sequence[str], sizes: Dict[str, int], target: int, rng: np.random.RandomState) -> List[str]:
    order = sorted(cands)
    rng.shuffle(order)
    val, total = [], 0
    for g in order:
        if total + sizes[g] <= target:
            val.append(g)
            total += sizes[g]
        if total == target:
            break
    return val


def make_assignment(rows: List[Dict[str, str]], presence: np.ndarray, k: int, seed: int, val_target: int,
                    max_tries: int) -> Dict:
    n = len(rows)
    groups = sorted({r["group"] for r in rows})
    sizes: Dict[str, int] = {}
    for r in rows:
        sizes[r["group"]] = sizes.get(r["group"], 0) + 1
    if len(groups) < k + 1:
        raise SystemExit(f"[ERROR] solo hay {len(groups)} grupos para k={k}")
    need = np.where(presence.any(axis=0))[0]
    last_missing: Dict = {}
    for attempt in range(max_tries):
        s = seed if attempt == 0 else seed + 10007 * attempt
        rng = np.random.RandomState(s)
        fold_of = assign_groups_to_folds(groups, sizes, k, rng)
        roles = np.empty((k, n), dtype=object)
        for f in range(k):
            test_g = {g for g in groups if fold_of[g] == f}
            rest = [g for g in groups if g not in test_g]
            val_g = set(pick_val_groups(rest, sizes, val_target, np.random.RandomState(s * 31 + f + 1)))
            for j, r in enumerate(rows):
                g = r["group"]
                roles[f, j] = "test" if g in test_g else ("val" if g in val_g else "train")
        missing = {}
        for f in range(k):
            for sp in SPLITS:
                idx = np.where(roles[f] == sp)[0]
                have = presence[idx][:, need].any(axis=0) if len(idx) else np.zeros(len(need), bool)
                lost = need[~have]
                if len(lost):
                    missing[f"fold{f}/{sp}"] = [int(c) for c in lost]
        if not missing:
            return {"roles": roles, "fold_of": fold_of, "seed_used": s, "attempt": attempt, "coverage_ok": True, "missing": {}}
        last_missing = missing
    return {"roles": roles, "fold_of": fold_of, "seed_used": s, "attempt": max_tries - 1, "coverage_ok": False,
            "missing": last_missing}


def fingerprint_assignment(rows: List[Dict[str, str]], roles: np.ndarray) -> str:
    h = hashlib.sha1()
    for j, r in enumerate(rows):
        h.update((r["sample_name"] + "|" + ",".join(str(x) for x in roles[:, j]) + "\n").encode())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------
# Escritura
# ------------------------------------------------------------------------------------------------
def write_fold(src: Path, out_root: Path, fold_name: str, f: int, rows: List[Dict[str, str]], roles: np.ndarray,
               Xall: np.ndarray, Yall: np.ndarray, info: Dict, verify: bool = True) -> Path:
    final = out_root / fold_name
    tmp = out_root / f".tmp_{fold_name}"
    if final.exists():
        raise SystemExit(f"[ERROR] ya existe {final}: no se sobrescribe")
    if tmp.exists():
        raise SystemExit(f"[ERROR] queda una carpeta temporal {tmp} de un intento anterior; revísela y bórrela a mano si no sirve")
    (tmp / "artifacts").mkdir(parents=True)
    index_by_split: Dict[str, List[Dict[str, str]]] = {}
    for sp in SPLITS:
        idxs = [j for j in range(len(rows)) if roles[f, j] == sp]
        np.savez_compressed(tmp / f"X_{sp}.npz", X=Xall[idxs])
        np.savez_compressed(tmp / f"Y_{sp}.npz", Y=Yall[idxs])
        out_rows = []
        for r_i, g in enumerate(idxs):
            src_r = {k: v for k, v in rows[g].items() if k not in ("row_i", "idx", "group")}
            out_rows.append({"row_i": r_i, **src_r, "idx": g, "group": rows[g]["group"]})
        dt.validate_index([{k: str(v) for k, v in r.items()} for r in out_rows], len(idxs), sp, "06_make_kfold")
        dt.write_index(dt.index_path(tmp, sp), out_rows, ("row_i", "sample_name", "patient_id", "jaw"))
        index_by_split[sp] = out_rows
    leak = dt.check_no_patient_leak({k: [{kk: str(vv) for kk, vv in r.items()} for r in v] for k, v in index_by_split.items()})
    if any(v > 0 for v in leak.values()):
        raise SystemExit(f"[ERROR] fold {f}: pacientes compartidos entre splits {leak} (no debería pasar)")
    lm = src / "artifacts" / "label_map.json"
    if lm.exists():
        shutil.copy2(lm, tmp / "artifacts" / "label_map.json")
    meta = {}
    sm = src / "artifacts" / "meta.json"
    if sm.exists():
        meta = json.loads(sm.read_text(encoding="utf-8"))
    meta.update({
        "script": "06_make_kfold.py", "derived_from": str(src), "n_samples": int(len(rows)),
        "split_by_patient": True, "patient_leak": leak,
        "ratios": {sp: len(index_by_split[sp]) / len(rows) for sp in SPLITS},
        "kfold": {**info, "fold": f, "n_train": len(index_by_split["train"]), "n_val": len(index_by_split["val"]),
                  "n_test": len(index_by_split["test"])},
        "index_has_row_i": True, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    (tmp / "artifacts" / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if verify:   # relee el disco y compara con el origen (primera y última fila de cada split + nombres)
        for sp in SPLITS:
            idxs = [j for j in range(len(rows)) if roles[f, j] == sp]
            X = np.load(tmp / f"X_{sp}.npz")["X"]
            Y = np.load(tmp / f"Y_{sp}.npz")["Y"]
            ix = dt.read_index(dt.index_path(tmp, sp))
            if X.shape[0] != len(idxs) or [r["sample_name"] for r in ix] != [rows[g]["sample_name"] for g in idxs]:
                raise SystemExit(f"[ERROR] verificación fold {f}/{sp}: nombres o tamaños distintos a lo asignado")
            for j in {0, len(idxs) - 1} if idxs else set():
                if not (np.array_equal(X[j], Xall[idxs[j]]) and np.array_equal(Y[j], Yall[idxs[j]])):
                    raise SystemExit(f"[ERROR] verificación fold {f}/{sp}: la fila {j} no coincide con el origen")
    os.rename(tmp, final)
    return final


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src_merged", required=True, help="merged_* de origen (p. ej. ..._upper_only_splitseed42)")
    ap.add_argument("--out_root", required=True, help="carpeta donde se crean los merged de fold (p. ej. data/Teeth_3ds)")
    ap.add_argument("--index_dir", default=None, help="carpeta con index_{train,val,test}.csv (row_i,sample_name) si el merged de origen "
                    "no los trae (merged antiguo); se generan con recuperar_nombres_casos.py")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.1, help="fracción del total que va a val (0.1 -> 95 de 950)")
    ap.add_argument("--val_size", type=int, default=None, help="tamaño absoluto de val (reemplaza a --val_frac)")
    ap.add_argument("--patient_regex", default=None, help="regex con 1 grupo para derivar patient_id desde sample_name")
    ap.add_argument("--groups_csv", default=None, help="CSV sample_name,group: casos que deben ir siempre juntos")
    ap.add_argument("--allow_unknown_groups", action="store_true")
    ap.add_argument("--folds", default=None, help="subconjunto de folds a escribir, p. ej. 0,1 (por defecto todos)")
    ap.add_argument("--name", default=None, help="prefijo de los merged de fold (por defecto: origen sin _splitseedS + _kfold{k}seed{seed})")
    ap.add_argument("--max_tries", type=int, default=50)
    ap.add_argument("--allow_missing_coverage", action="store_true")
    ap.add_argument("--assignment_only", action="store_true", help="escribe solo el CSV/meta de asignación")
    ap.add_argument("--dry_run", action="store_true", help="muestra el plan y no escribe nada")
    ap.add_argument("--skip_disk_check", action="store_true")
    ap.add_argument("--no_verify", action="store_true")
    args = ap.parse_args(argv)

    src = Path(args.src_merged).resolve()
    out_root = Path(args.out_root).resolve()
    k = int(args.k)
    if k < 2:
        raise SystemExit("[ERROR] --k debe ser >= 2")
    base = re.sub(r"_splitseed\d+$", "", src.name)
    prefix = args.name or f"{base}_kfold{k}seed{args.seed}"
    index_dir = Path(args.index_dir).expanduser().resolve() if args.index_dir else None
    rows = load_src_rows(src, index_dir)
    n = len(rows)
    derive_groups(rows, args.patient_regex, Path(args.groups_csv) if args.groups_csv else None, args.allow_unknown_groups)
    _, Yall = load_arrays(src, rows, want_x=False)
    C = int(Yall.max()) + 1
    presence = np.zeros((n, C), dtype=bool)
    for j in range(n):
        presence[j, np.unique(Yall[j])] = True
    val_target = int(args.val_size) if args.val_size is not None else int(round(n * float(args.val_frac)))
    res = make_assignment(rows, presence, k, int(args.seed), val_target, int(args.max_tries))
    roles = res["roles"]
    fp = fingerprint_assignment(rows, roles)
    ngroups = len({r["group"] for r in rows})
    print(f"[INFO] origen: {src}")
    print(f"[INFO] {n} muestras | {ngroups} grupos | {C} clases | k={k} | val objetivo={val_target} | semilla usada={res['seed_used']} "
          f"(intento {res['attempt']}) | huella SHA-1={fp}")
    for f in range(k):
        cnt = {sp: int((roles[f] == sp).sum()) for sp in SPLITS}
        print(f"  fold {f}: train={cnt['train']} val={cnt['val']} test={cnt['test']}")
    if not res["coverage_ok"]:
        msg = f"clases ausentes en algún split: {res['missing']}"
        if args.allow_missing_coverage:
            print(f"[WARN] {msg}")
        else:
            raise SystemExit(f"[ERROR] {msg}. Suba --max_tries, cambie --seed o use --allow_missing_coverage")
    else:
        print("[OK] cobertura: todas las clases presentes en train, val y test de los k folds")
    test_count = np.zeros(n, dtype=int)
    for f in range(k):
        test_count += (roles[f] == "test")
    assert (test_count == 1).all()                                 # cada muestra es test una sola vez
    sel = list(range(k)) if args.folds is None else [int(x) for x in args.folds.split(",")]
    if any(f < 0 or f >= k for f in sel):
        raise SystemExit("[ERROR] --folds fuera de rango")

    names = [f"{prefix}_f{f}" for f in sel]
    ad = out_root / "kfold_assignments"
    csv_path, meta_path = ad / f"{prefix}_assignment.csv", ad / f"{prefix}_assignment_meta.json"
    targets = [csv_path, meta_path] + ([] if args.assignment_only else [out_root / nm for nm in names])
    clash = [str(t) for t in targets if t.exists()]
    raw_gb = 0.0
    if not args.assignment_only:
        P = int(np.load(src / "Y_train.npz")["Y"].shape[1])
        raw_gb = n * P * (12 + 4) * len(sel) / 1e9
        print(f"[INFO] tamaño sin comprimir de los {len(sel)} folds ≈ {raw_gb:.1f} GB (comprimido suele ser bastante menos)")
    if args.dry_run:
        print("[DRY] no se escribe nada. Destinos:")
        for t in targets:
            print(f"   {'YA EXISTE ' if t.exists() else 'nuevo     '}{t}")
        return 1 if clash else 0
    if clash:
        raise SystemExit("[ERROR] ya existen (no se sobrescribe nada):\n  " + "\n  ".join(clash))
    out_root.mkdir(parents=True, exist_ok=True)
    if not args.assignment_only and not args.skip_disk_check:
        free = shutil.disk_usage(out_root).free / 1e9
        if free < raw_gb * 0.6:
            raise SystemExit(f"[ERROR] espacio libre {free:.1f} GB < 60 % de lo estimado ({raw_gb:.1f} GB). Use --skip_disk_check si sabe lo que hace")
    ad.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_name", "patient_id", "group", "test_fold", "source_split", "source_row"] + [f"role_f{f}" for f in range(k)])
        for j, r in enumerate(rows):
            tf = int(np.where(roles[:, j] == "test")[0][0])
            w.writerow([r["sample_name"], r["patient_id"], r["group"], tf, r["source_split"], r["source_row"]] + [roles[f, j] for f in range(k)])
    info = {"k": k, "seed": int(args.seed), "seed_used": int(res["seed_used"]), "attempt": int(res["attempt"]),
            "val_target": val_target, "n_groups": ngroups, "fingerprint_sha1": fp, "prefix": prefix, "src_merged": str(src), "index_dir": str(index_dir) if index_dir else None,
            "coverage_ok": bool(res["coverage_ok"]), "assignment_csv": str(csv_path)}
    meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[SAVE] {csv_path}")
    if args.assignment_only:
        return 0
    Xall, Yall = load_arrays(src, rows, want_x=True)
    for f, nm in zip(sel, names):
        t0 = time.time()
        d = write_fold(src, out_root, nm, f, rows, roles, Xall, Yall, info, verify=not args.no_verify)
        print(f"[SAVE] {d}  ({time.time() - t0:.0f} s)")
    print("[DONE] siguiente paso: scripts_last_version/run_kfold.sh (MODE=build) para pasar cada fold por el constructor a 8192 puntos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
