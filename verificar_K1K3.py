#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verificar_K1K3.py  -  SOLO LECTURA

Recalcula, desde las carpetas de corridas (outputs/*/*/.../test_metrics_filtered.json + run_meta.json),
las cifras de las laminas K1, K2 y K3 y las compara con lo que dicen las laminas.
  - No escribe nada dentro del repo, no borra, no mueve, no modifica ninguna corrida.
  - No usa numpy ni pandas (solo libreria estandar).
Uso (desde la carpeta del repo):
  cd ~/Tesis_Amaro && nice -n 19 taskset -c 0 python3 -I ~/verificar_K1K3.py | tee ~/verif_K1K3_$(date +%Y%m%d_%H%M).txt
Estados:  OK = calza | REVISAR = no calza (leer la nota) | FALTA = no se encontro la corrida.
"""
import os, re, sys, json, glob, statistics as st, collections

ROOT = os.environ.get("REPO") or os.getcwd()
if not os.path.isdir(os.path.join(ROOT, "outputs")):
    sys.exit("No encuentro la carpeta outputs/ en %s (ejecuta el script desde la carpeta del repo)." % ROOT)

FAM = {"pointnet_classic": "PN", "pointnetpp": "PN++", "dgcnn": "DGCNN", "pointnettransformer": "PN-T"}
ORD = ["PN", "PN++", "DGCNN", "PN-T"]
SPL = [1, 7, 21, 42, 100]


def jl(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def fl(x):
    try:
        return float(x)
    except Exception:
        return None


# ------------------------------------------------------------------ 1) leer todas las corridas terminadas
R = []
patrones = [os.path.join(ROOT, "outputs", "*", "*", "*", "test_metrics_filtered.json"),
            os.path.join(ROOT, "outputs", "*", "*", "*", "*", "test_metrics_filtered.json")]
for pat in patrones:
    for tm in glob.glob(pat):
        d = os.path.dirname(tm)
        rel = os.path.relpath(d, ROOT).split(os.sep)
        fam = FAM.get(rel[1])
        if not fam:
            continue
        m = jl(tm)
        if not m or fl(m.get("f1_macro")) is None:
            continue
        rm = jl(os.path.join(d, "run_meta.json")) or {}
        data_dir = (rm.get("data_dir") or "").rstrip("/")
        dd = os.path.basename(data_dir)
        run = rel[-1]
        grupo = rel[2]
        mN = re.search(r"fixed_split/(\d+)/", data_dir)
        sp = re.search(r"splitseed(\d+)", dd) or re.search(r"splitseed(\d+)", run)
        split = int(sp.group(1)) if sp else (42 if re.search(r"seed42", dd) else None)
        ts = re.search(r"trainseed(\d+)", run)
        trainseed = ts.group(1) if ts else str(rm.get("seed", ""))
        R.append(dict(fam=fam, grupo=grupo, run=run, path="/".join(rel), dd=dd,
                      N=mN.group(1) if mN else "", f1=float(m["f1_macro"]), d21=fl(m.get("d21_f1")),
                      split=split, ts=trainseed, end=str(rm.get("end_time", "")),
                      kfold=("kfold" in dd.lower() or "kfold" in run.lower() or "kfold" in grupo.lower())))

dup_aviso = []


def juntar(items, clave_split=True):
    """items -> {split: f1}; si hay duplicados se queda con el mas reciente y avisa si difieren."""
    out, fin = {}, {}
    for r in items:
        k = r["split"]
        if k in out:
            if abs(out[k] - r["f1"]) > 0.0006:
                dup_aviso.append("%s %s split %s: %.4f vs %.4f (%s)" % (r["fam"], r["grupo"], k, out[k], r["f1"], r["run"]))
            if r["end"] <= fin[k]:
                continue
        out[k], fin[k] = r["f1"], r["end"]
    return out


def sel(fam, **c):
    res = []
    for r in R:
        if r["fam"] != fam or r["kfold"] or r["ts"] not in ("42", ""):
            continue
        dd = r["dd"]
        if "BARAJADO" in dd:
            continue
        samp = "fps" if dd.startswith("fps") else ("random" if dd.startswith("random") else ("old" if dd.startswith("upper_only_splitseed") else ""))
        aug = "aligned" if "ALIGNED" in dd else ("noaug" if "noaug" in dd else ("aug2" if "aug2" in dd else ""))
        fondo = "natural" if "NATURAL" in dd else "cap08"
        ok = True
        for k, v in c.items():
            val = {"samp": samp, "aug": aug, "fondo": fondo, "N": r["N"], "grupo": r["grupo"]}[k]
            if callable(v):
                ok = ok and v(val)
            else:
                ok = ok and (val == v)
        if ok:
            res.append(r)
    return res


def media(d, keys):
    v = [d[k] for k in keys if k in d]
    return st.mean(v) if v else None


def f4(x):
    return "  --  " if x is None else "%.4f" % x


def f3(x):
    return " -- " if x is None else "%.3f" % x


def est(val, esp, tol):
    if val is None:
        return "FALTA"
    return "OK" if abs(val - esp) <= tol else "REVISAR"


def sg(x, n=3):
    return "  --  " if x is None else ("%+." + str(n) + "f") % x


print("=" * 100)
print("VERIFICACION K1/K2/K3 (solo lectura)   repo: %s" % ROOT)
print("corridas terminadas leidas: %d  | por modelo: %s" % (len(R), dict(collections.Counter(r["fam"] for r in R))))
print("=" * 100)

# ------------------------------------------------------------------ 2) cifras de la TESIS (particion 42, copias erroneas)
print("\n[1] CIFRAS DE LA TESIS (particion 42)  <->  columnas 'Tesis' de K1 y K2  (Tablas 6.4, 6.5, 6.6 del manuscrito)")
THESIS = {"PN": dict(aug=.865, noaug=.900, fps=.914, p12=.853), "PN++": dict(aug=.924, noaug=.923, fps=.932, p12=.927),
          "DGCNN": dict(aug=.913, noaug=.922, fps=.942, p12=.916), "PN-T": dict(aug=.836, noaug=.862, fps=.890, p12=.829)}
RUTAS = {
    "aug": {"PN": "pointnet_classic/grid_pro_runner_v1/exp03_*", "PN++": "pointnetpp/grid_pro_runner_v2/exp04_*",
            "DGCNN": "dgcnn/grid_pro_runner_v2_gpu1/exp06_*", "PN-T": "pointnettransformer/grid_pro_runner_v2_gpu0/exp13_*"},
    "noaug": {"PN": "pointnet_classic/ablation_noaugmentation/*", "PN++": "pointnetpp/ablation_noaugmentation/*",
              "DGCNN": "dgcnn/ablation_noaugmentation/*", "PN-T": "pointnettransformer/ablation_noaugmentation/*"},
    "fps": {"PN": "pointnet_classic/ablation_sampling/*", "PN++": "pointnetpp/ablation_sampling/*",
            "DGCNN": "dgcnn/ablation_sampling/*", "PN-T": "pointnettransformer/ablation_sampling/*"},
    "p12": {"PN": "pointnet_classic/run_best_model_experiment_with_12000/*", "PN++": "pointnetpp/run_best_model_experiment_with_12000/*",
            "DGCNN": "dgcnn/run_best_model_experiment_with_12000/*", "PN-T": "pointnettransformer/run_best_model_experiment_with_12000/*"}}
TH = {}
print("   modelo | %-26s | %-26s | %-26s | %-26s" % ("aleatorio CON aug (6.4/6.5)", "aleatorio SIN aug (6.4)", "FPS (6.5)", "12000 pts (6.6)"))
for m in ORD:
    cel = []
    for k in ("aug", "noaug", "fps", "p12"):
        v = None
        for d in sorted(glob.glob(os.path.join(ROOT, "outputs", RUTAS[k][m]))):
            j = jl(os.path.join(d, "test_metrics_filtered.json"))
            if j and fl(j.get("f1_macro")) is not None:
                v = float(j["f1_macro"])
                break
        TH[(m, k)] = v
        cel.append("%s tesis %.3f %-7s" % (f4(v), THESIS[m][k], est(v, THESIS[m][k], 0.0006)))
    print("   %-6s | %s | %s | %s | %s" % (m, cel[0], cel[1], cel[2], cel[3]))

# ------------------------------------------------------------------ 3) Tabla 6.1 (base, 5 particiones, copias erroneas)
print("\n[2] BASE DE LA TESIS, 5 particiones (copias erroneas)  <->  K3 columna 'BASE tesis' (Tabla 6.1)")
BASE_T = {"PN": .855, "PN++": .917, "DGCNN": .901, "PN-T": .830}
OLD = {}
for m in ORD:
    d = juntar(sel(m, samp="old"))
    OLD[m] = d
    mu = media(d, SPL) if all(s in d for s in SPL) else None
    print("   %-6s particiones %-22s media %s  K3/tesis %.3f  %s" % (m, sorted(d), f4(mu), BASE_T[m], est(mu, BASE_T[m], 0.0011)))

# ------------------------------------------------------------------ 4) corridas con aumentacion alineada (corregidas)
AL = {}
for m in ORD:
    AL[(m, "cap08", "8192")] = juntar(sel(m, samp="random", aug="aligned", fondo="cap08", N="8192"))
    AL[(m, "natural", "8192")] = juntar(sel(m, samp="random", aug="aligned", fondo="natural", N="8192"))
    AL[(m, "cap08", "12000")] = juntar(sel(m, samp="random", aug="aligned", fondo="cap08", N="12000"))
    AL[(m, "natural", "12000")] = juntar(sel(m, samp="random", aug="aligned", fondo="natural", N="12000"))
NO = {m: juntar(sel(m, samp="random", aug="noaug", fondo="cap08", N="8192")) for m in ORD}
NON = {m: juntar(sel(m, samp="random", aug="noaug", fondo="natural", N="8192")) for m in ORD}

print("\n[3] K1-A  EFECTO DE LA AUMENTACION (aleatorio, 8192, fondo controlado)")
print("    'con aug' = aumentacion ALINEADA; 'sin aug' = corridas sin aumentacion (la 42 es la de la tesis).")
K1A = {"PN": dict(c42=.915, d5=.012, k=5), "PN-T": dict(c42=.894, d5=.028, k=5),
       "PN++": dict(c42=.931), "DGCNN": dict(c42=.932)}
for m in ORD:
    no = dict(NO[m])
    if TH[(m, "noaug")] is not None:
        no[42] = TH[(m, "noaug")]
    al = AL[(m, "cap08", "8192")]
    pares = [s for s in SPL if s in no and s in al]
    dif = [al[s] - no[s] for s in pares]
    print("   %-6s sin aug: %s" % (m, "  ".join("s%d %s" % (s, f4(no.get(s))) for s in SPL)))
    print("          con aug: %s" % "  ".join("s%d %s" % (s, f4(al.get(s))) for s in SPL))
    e = K1A[m]
    c42 = al.get(42)
    linea = "          split 42 con aug %s (K1: %.3f -> %s)" % (f4(c42), e["c42"], est(c42, e["c42"], 0.0006))
    if len(pares) >= 1:
        linea += " | pares %d: dif media %s  aug gana %d/%d" % (len(pares), sg(st.mean(dif), 4), sum(1 for z in dif if z > 0), len(pares))
        if "d5" in e:
            linea += " (K1: %+.3f, %d/%d -> %s)" % (e["d5"], e["k"], 5, est(st.mean(dif), e["d5"], 0.0006) if len(pares) == 5 else "FALTA")
        else:
            linea += "  (K1 dice 'falta entrenar sin aumentacion')"
        if dif:
            linea += "\n          margen minimo de una particion: %s" % sg(min(dif), 4)
    print(linea)

print("\n[4] K1-B  CANTIDAD DE PUNTOS (aleatorio, aumentacion alineada)  8192 vs 12000, mismas particiones")
K1B = {"PN": (.915, .915, -.0005, 2), "PN-T": (.889, .887, -.0019, 2)}
todas = []
for m in ("PN", "PN-T", "PN++", "DGCNN"):
    for fo in ("cap08", "natural"):
        a, b = AL[(m, fo, "8192")], AL[(m, fo, "12000")]
        pares = sorted(s for s in b if s in a)
        if not pares:
            if fo == "cap08":
                print("   %-6s %-8s sin corridas de 12000 con aumentacion alineada (K1: 'no hay corrida con etiquetas correctas')" % (m, fo))
            continue
        dif = [b[s] - a[s] for s in pares]
        todas += dif
        linea = "   %-6s %-8s particiones %-14s 8192 %s -> 12000 %s  dif %s  12000 gana %d/%d" % (
            m, fo, pares, f4(st.mean(a[s] for s in pares)), f4(st.mean(b[s] for s in pares)), sg(st.mean(dif), 4), sum(1 for z in dif if z > 0), len(dif))
        if fo == "cap08" and m in K1B:
            e = K1B[m]
            linea += "  | K1: %.3f -> %.3f (%+.4f, %d/5) %s" % (e[0], e[1], e[2], e[3], est(st.mean(dif), e[2], 0.0012) if len(pares) == 5 else "REVISAR (hay %d particiones, K1 usa 5)" % len(pares))
        print(linea)
if todas:
    print("   todas las comparaciones: %d | mediana %s | 12000 mejor en %d  (K1: 20, mediana -0.0012, 9/20)  %s" % (
        len(todas), sg(st.median(todas), 4), sum(1 for z in todas if z > 0), est(st.median(todas), -.0012, 0.0006) if len(todas) == 20 else "REVISAR (n=%d)" % len(todas)))

# ------------------------------------------------------------------ 5) FPS vs aleatorio corregido (K2) y ranking (K3)
print("\n[5] K2  FPS (aumentacion con etiquetas correctas) vs ALEATORIO corregido, 5 particiones")
FPSA = {m: juntar(sel(m, grupo=lambda g: ("real_splits" in g and "FPS" in g))) for m in ORD}
K2 = {"PN": (.915, .913, -.0025, 4), "PN++": (.930, .927, -.0022, 3), "DGCNN": (.935, .942, +.0077, 4), "PN-T": (.889, .893, +.0035, 3)}
med_rand, med_fps = {}, {}
for m in ORD:
    a, f = AL[(m, "cap08", "8192")], FPSA[m]
    pares = [s for s in SPL if s in a and s in f]
    if len(pares) < 5:
        print("   %-6s particiones comunes: %s  -> FALTA" % (m, pares))
        continue
    mr, mf = st.mean(a[s] for s in pares), st.mean(f[s] for s in pares)
    med_rand[m], med_fps[m] = mr, mf
    dif = [f[s] - a[s] for s in pares]
    k = sum(1 for z in dif if z > 0)
    e = K2[m]
    print("   %-6s aleatorio %s (K2 %.3f %s) | FPS %s (K2 %.3f %s) | dif %s (K2 %+.3f) %s | FPS gana %d/5 (K2 %d/5) %s" % (
        m, f4(mr), e[0], est(mr, e[0], 0.0006), f4(mf), e[1], est(mf, e[1], 0.0006), sg(mf - mr, 4), e[2], est(mf - mr, e[2], 0.0006), k, e[3],
        "OK" if k == e[3] else "REVISAR"))
print("    NOTA: K1, K2 y K3 usan la metrica que quedo al terminar el entrenamiento (test_metrics_filtered.json), la misma fuente de la tesis.")
print("          La re-inferencia (inference_sin_cap) puede diferir hasta ~0.009 por particion en PN++ y PN-T; no se usa aqui.")

print("\n[6] K3  ORDEN DE LOS MODELOS")
ordtxt = lambda d: " > ".join(sorted(d, key=lambda k: -d[k])) if len(d) == 4 else "FALTA"
old_m = {m: media(OLD[m], SPL) for m in ORD if all(s in OLD[m] for s in SPL)}
print("   BASE tesis      : %-28s (K3: PN++ > DGCNN > PN > PN-T)" % ordtxt(old_m))
print("   BASE corregido  : %-28s (K3: DGCNN > PN++ > PN > PN-T)" % ordtxt(med_rand))
print("   FPS 5 particiones: %-27s (K3: DGCNN > PN++ > PN > PN-T)" % ordtxt(med_fps))
if "DGCNN" in med_rand and "PN++" in med_rand:
    print("   DGCNN - PN++ (base corregida) %s (K3: +0.005) | (FPS) %s (K3: +0.015)" % (
        sg(med_rand["DGCNN"] - med_rand["PN++"], 4), sg(med_fps["DGCNN"] - med_fps["PN++"], 4) if "DGCNN" in med_fps and "PN++" in med_fps else "--"))

# ------------------------------------------------------------------ 6) lo que falta
print("\n[7] QUE HAY DE 'SIN AUMENTACION' EN PN++ Y DGCNN (para actualizar K1 cuando terminen)")
for m in ("PN++", "DGCNN"):
    no = dict(NO[m])
    print("   %-6s sin aug, fondo controlado: particiones %s | natural: %s | thesis(42) %s" % (m, sorted(no), sorted(NON[m]), f4(TH[(m, "noaug")])))

if dup_aviso:
    print("\n[AVISO] Corridas duplicadas con valores distintos (se uso la mas reciente):")
    for x in dup_aviso[:15]:
        print("   -", x)
print("\nFIN. Si algo sale REVISAR, pegame este archivo completo: no se modifico nada.")
