#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Arma QUALI_CASES_FINAL_FPS: los MISMOS 3 pacientes de QUALI_CASES_V17, pero con las predicciones de los
4 modelos FINALES (FPS 8192 + aumentación correcta, split 42, trainseed 42).

- SOLO numpy (no importa torch: el entorno tiene numpy 1.26 y 2.2 mezclados).
- No modifica nada existente: escribe en una carpeta .tmp y al final la renombra. Si el destino existe, se detiene.
- Identifica cada paciente por geometría (no asume que la fila del test FPS sea la misma que la del test original)
  y alinea la nube FPS al marco de coordenadas de la nube original.
"""
import os, sys, re, json, time, shutil, argparse
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path.home() / "Tesis_Amaro"))
ARGS = ap.parse_args()
ROOT = Path(ARGS.root)

OLD = ROOT / "case_comparisons" / "QUALI_CASES_V17"
NEW = ROOT / "case_comparisons" / "QUALI_CASES_FINAL_FPS"
PROV = ROOT / "case_comparisons" / "QUALI_CASES_FINAL_FPS_provenance.json"
CAPPED = ROOT / "data/Teeth_3ds/fixed_split/8192/fps_multiseed_splitseed42_subseed42_aug2_v1"
PREDS = ROOT / "outputs/inference_sin_cap/fps5_preds"
MODELS = {"pointnet": "pointnet", "pointnetpp": "pointnetpp", "dgcnn": "dgcnn", "pointnettransformer": "transformer"}
CASES = ["best_row091_01MAVT6A_upper", "median_row089_015RHV4X_upper", "worst_row071_3EU06ZN9_upper"]
VARIANTS = [("xyz_labels", "gt_labels", "pred_labels"), ("xyz", "gt", "pred")]
C, BG, D21 = 15, 0, 8

# valores ya conocidos (para contrastar): (d21, F1 macro)
EXPECT_FINAL_TESIS = {("worst", "dgcnn"): (0.304, 0.370), ("worst", "pointnettransformer"): (0.734, 0.347)}
EXPECT_FIG_L23 = {("worst", "dgcnn"): (0.169, 0.269), ("worst", "pointnettransformer"): (0.265, 0.179)}


def die(msg):
    print("\n[ABORTO] " + msg + "\nNo se escribió nada (o solo una carpeta .tmp que puedes ignorar).")
    sys.exit(1)


if NEW.exists() or PROV.exists():
    die(f"ya existe {NEW} o {PROV}: no piso nada. Renómbralos con mv si quieres regenerar.")
for p in (OLD, CAPPED, PREDS):
    if not p.exists():
        die(f"no existe {p}")

sys.path.insert(0, str(ROOT / "scripts_last_version"))
import infer_test_sin_control_fondo as M  # solo numpy al importar

M.TEETH[:] = M.parse_teeth("d11:1,d21:8,d22:9")


def nn(a, b, chunk=512):
    """vecino más cercano en b de cada punto de a -> (índices, distancias); float64."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    b2 = (b * b).sum(1)
    idx = np.empty(len(a), np.int64); dist = np.empty(len(a))
    for i in range(0, len(a), chunk):
        ai = a[i:i + chunk]
        d2 = (ai * ai).sum(1)[:, None] + b2[None, :] - 2.0 * ai @ b.T
        j = d2.argmin(1)
        idx[i:i + chunk] = j
        dist[i:i + chunk] = np.sqrt(np.maximum(d2[np.arange(len(ai)), j], 0.0))
    return idx, dist


def pick(x, n):
    return x if len(x) <= n else x[np.linspace(0, len(x) - 1, n).astype(int)]


def chamfer(a, b):
    return 0.5 * (nn(a, b)[1].mean() + nn(b, a)[1].mean())


def fit_similarity(src, dst, iters=6, n=3072):
    """s, t con s*src + t ~ dst (escala uniforme + traslación; sin rotación)."""
    src = np.asarray(src, np.float64); dst = np.asarray(dst, np.float64)
    ss = pick(src, n)
    s = np.linalg.norm(dst - dst.mean(0), axis=1).max() / np.linalg.norm(src - src.mean(0), axis=1).max()
    t = dst.mean(0) - s * src.mean(0)
    for _ in range(iters):
        j, _ = nn(s * ss + t, dst)
        q = dst[j]
        a, b = ss - ss.mean(0), q - q.mean(0)
        s = float((a * b).sum() / (a * a).sum())
        t = q.mean(0) - s * ss.mean(0)
    return s, t


def unwrap(arr):
    """igual que unwrap_object_array del visualizador: los .npy originales pueden ser arreglos de objetos."""
    if not isinstance(arr, np.ndarray):
        return np.asarray(arr)
    if arr.dtype != object:
        return arr
    if arr.shape == ():
        return np.asarray(arr.item())
    if arr.size == 1:
        return np.asarray(arr.reshape(-1)[0])
    return np.asarray(arr.tolist())


def load_xyz(p):
    x = np.asarray(unwrap(np.load(p, allow_pickle=True)))
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    x = x.squeeze()
    if x.ndim != 2 or x.shape[1] < 3:
        die(f"xyz con forma inesperada {x.shape} en {p}")
    return x[:, :3].astype(np.float64)


def load_lab(p):
    return np.asarray(unwrap(np.load(p, allow_pickle=True))).squeeze().reshape(-1).astype(np.int64)


def find_variant(d):
    for a, b, c in VARIANTS:
        if (d / f"{a}.npy").exists() and (d / f"{b}.npy").exists() and (d / f"{c}.npy").exists():
            return a, b, c
    die(f"no encuentro xyz/gt/pred .npy en {d}")


t0 = time.time()
X = np.load(CAPPED / "X_test.npz")["X"].astype(np.float32)
Y = np.load(CAPPED / "Y_test.npz")["Y"].astype(np.int64)
print(f"[datos] FPS test: X={X.shape} Y={Y.shape}")
PR = {}
for mdir, tag in MODELS.items():
    f = PREDS / f"{tag}_splitseed42_trainseed42" / "preds_ref_capped.npz"
    if not f.exists():
        die(f"falta {f}")
    z = np.load(f)
    PR[mdir] = (z["pred"], z["gt"])
    if z["pred"].shape != Y.shape or not np.array_equal(z["gt"].astype(np.int64), Y):
        die(f"{f}: forma o gt distintos del test FPS")

plan = {}
for case in CASES:
    short = case.split("_")[0]
    cdir = OLD / case
    if not cdir.is_dir():
        die(f"no existe {cdir}")
    va, vb, vc = find_variant(cdir / "pointnet")
    oxyz = load_xyz(cdir / "pointnet" / f"{va}.npy")
    ogt = load_lab(cdir / "pointnet" / f"{vb}.npy")
    mrow = re.search(r"row(\d+)", case)
    meta_f = cdir / "meta.json"
    meta = json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.exists() else {}
    row_old = int(meta.get("row_i", int(mrow.group(1)) if mrow else -1))
    print(f"\n[{case}] xyz original {oxyz.shape}, centro {np.round(oxyz.mean(0), 3)}, radio máx {np.linalg.norm(oxyz - oxyz.mean(0), axis=1).max():.3f}; fila en test original: {row_old}")

    # 1) búsqueda gruesa en todas las filas (nubes normalizadas, 2048 puntos)
    on = pick(M.normalize_unit_sphere_np(oxyz.astype(np.float32)).astype(np.float64), 2048)
    coarse = np.array([chamfer(on, pick(M.normalize_unit_sphere_np(X[i]).astype(np.float64), 2048)) for i in range(len(X))])
    top = list(np.argsort(coarse)[:5])
    if row_old in range(len(X)) and row_old not in top:
        top.append(row_old)
    # 2) refinamiento con alineación escala+traslación, sobre los candidatos
    ref = {}
    for i in top:
        s, t = fit_similarity(X[i], oxyz)
        p = s * X[i].astype(np.float64) + t
        ref[int(i)] = (chamfer(pick(p, 4096), pick(oxyz, 4096)), s, t)
    order = sorted(ref, key=lambda k: ref[k][0])
    best = order[0]; second = order[1]
    margin = ref[second][0] / max(ref[best][0], 1e-12)
    print(f"  fila FPS elegida: {best} (residuo {ref[best][0]:.4f}); segunda: {second} ({ref[second][0]:.4f}); margen x{margin:.1f}; "
          f"coincide con la fila original: {'sí' if best == row_old else 'NO (el orden del split FPS es distinto)'}")
    if margin < 1.3:
        die(f"{case}: no distingo con claridad al paciente (margen x{margin:.2f} < 1.3).")
    s, t = ref[best][1], ref[best][2]
    p = s * X[best].astype(np.float64) + t
    j, _ = nn(p, oxyz)
    agree_all = float((Y[best] == ogt[j]).mean())
    mt = Y[best] > 0
    agree_teeth = float((Y[best][mt] == ogt[j][mt]).mean()) if mt.any() else float("nan")
    print(f"  acuerdo de etiquetas FPS vs original (vecino más cercano): todos {agree_all:.3f} | dientes {agree_teeth:.3f}; escala {s:.4f}, traslación {np.round(t, 3)}")
    if agree_all < 0.80:
        die(f"{case}: acuerdo de etiquetas {agree_all:.3f} < 0.80, no es el mismo paciente o el marco no calza.")
    plan[case] = dict(short=short, best=best, s=float(s), t=[float(v) for v in t], margin=float(margin),
                      agree_all=agree_all, agree_teeth=agree_teeth, row_old=row_old, meta=meta,
                      variant=(va, vb, vc), xyz_new=(s * X[best].astype(np.float64) + t).astype(np.float32))

# 3) escribir (carpeta temporal y rename al final) + tabla de métricas
tmp = NEW.parent / f"{NEW.name}.tmp_{os.getpid()}"
tmp.mkdir(parents=True)
rows_out = []
for case, P in plan.items():
    cnew = tmp / case
    cnew.mkdir()
    # copia lo que el visualizador usa del caso original (malla y bundle en common/, mallas sueltas, json)
    ocase = OLD / case
    if (ocase / "common").is_dir():
        shutil.copytree(ocase / "common", cnew / "common", symlinks=True)
    for q in ocase.iterdir():
        if q.is_file() and q.suffix.lower() in (".obj", ".ply", ".stl", ".json"):
            shutil.copy2(q, cnew / q.name)
    meta = dict(P["meta"])
    meta["row_i_fps"] = P["best"]
    meta["source_predictions"] = "modelos finales FPS 8192 + aug corregida, split 42, trainseed 42 (fps5_preds)"
    (cnew / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    va, vb, vc = P["variant"]
    for mdir in MODELS:
        odir = OLD / case / mdir
        if not odir.is_dir():
            die(f"(ya escribí en {tmp}) falta {odir}")
        o_gt = load_lab(odir / f"{vb}.npy"); o_pr = load_lab(odir / f"{vc}.npy")
        pr_new, gt_new = PR[mdir][0][P["best"]], PR[mdir][1][P["best"]]
        if pr_new.min() < 0:
            die(f"(ya escribí en {tmp}) predicción ignorada (-1) en {case}/{mdir}")
        nd = cnew / mdir
        nd.mkdir()
        np.save(nd / f"{va}.npy", P["xyz_new"])
        np.save(nd / f"{vb}.npy", gt_new.astype(np.int64))
        np.save(nd / f"{vc}.npy", pr_new.astype(np.int64))
        mo, _ = M.sample_metrics(o_pr, o_gt, C, BG, D21)
        mn, _ = M.sample_metrics(pr_new.astype(np.int64), gt_new.astype(np.int64), C, BG, D21)
        rows_out.append((P["short"], mdir, mo, mn))

print("\n=== métricas por caso y modelo: (d21 / F1 macro) ===")
print(f"{'caso':7s}{'modelo':20s}| {'INICIAL tesis':15s}{'INICIAL figura':15s}| {'FINAL tesis':15s}{'FINAL figura':15s}")
for short, mdir, mo, mn in rows_out:
    print(f"{short:7s}{mdir:20s}| {mo['d21_f1']:.3f} / {mo['f1_macro']:.3f}  {mo['d21_f1_withbg']:.3f} / {mo['f1_macro_withbg']:.3f}  "
          f"| {mn['d21_f1']:.3f} / {mn['f1_macro']:.3f}  {mn['d21_f1_withbg']:.3f} / {mn['f1_macro_withbg']:.3f}")
print("(tesis = excluye puntos gt=fondo; figura = cuenta todos los puntos, como el visualizador)")
for short, mdir, mo, mn in rows_out:
    if (short, mdir) in EXPECT_FINAL_TESIS:
        e = EXPECT_FINAL_TESIS[(short, mdir)]
        ok = abs(mn["d21_f1"] - e[0]) <= 0.002 and abs(mn["f1_macro"] - e[1]) <= 0.002
        print(f"  contraste FINAL tesis {short}/{mdir}: obtenido {mn['d21_f1']:.3f}/{mn['f1_macro']:.3f} vs esperado {e[0]:.3f}/{e[1]:.3f} -> {'OK' if ok else 'REVISAR'}")
    if (short, mdir) in EXPECT_FIG_L23:
        e = EXPECT_FIG_L23[(short, mdir)]
        ok = abs(mo["d21_f1_withbg"] - e[0]) <= 0.002 and abs(mo["f1_macro_withbg"] - e[1]) <= 0.002
        print(f"  contraste INICIAL figura (lámina 23) {short}/{mdir}: obtenido {mo['d21_f1_withbg']:.3f}/{mo['f1_macro_withbg']:.3f} vs lámina {e[0]:.3f}/{e[1]:.3f} -> {'OK' if ok else 'REVISAR'}")

os.rename(tmp, NEW)
PROV.write_text(json.dumps({
    "creado": time.strftime("%Y-%m-%d %H:%M:%S"),
    "origen_predicciones": str(PREDS), "origen_xyz": str(CAPPED / "X_test.npz"), "casos_originales": str(OLD),
    "casos": {c: {k: v for k, v in P.items() if k not in ("xyz_new", "meta")} for c, P in plan.items()},
}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(f"\n[OK] creado {NEW}  ({time.time() - t0:.0f}s)\n     detalle: {PROV}")
