import glob, json, os, re
FAM = {"pointnet_classic": "pointnet", "pointnettransformer": "pntransformer", "pointnetpp": "pointnetpp", "dgcnn": "dgcnn"}
runs = sorted(set(glob.glob("outputs/*/*/run_meta.json") + glob.glob("outputs/*/*/*/run_meta.json")))
hechas = {os.path.basename(os.path.dirname(p)) for p in glob.glob("outputs/inference_sin_cap/**/summary.json", recursive=True)}
cmds = []
for mp in runs:
    d = os.path.dirname(mp)
    try:
        s = json.dumps(json.load(open(mp)))
    except Exception:
        continue
    m = re.search(r"[^\"' ]*random_upper_only_seed42_aug2_ALIGNED(?:_NATURAL)?(?=[\"' /])", s)
    if not m or "splitseed" in m.group(0):
        continue
    ok = os.path.exists(d + "/best.pt") and os.path.exists(d + "/test_metrics_filtered.json")
    fam = FAM.get(d.split("/")[1], "?")
    estado = "TIENE_INFER" if os.path.basename(d) in hechas else ("FALTA_INFER" if ok else "SIN_best.pt_o_json")
    print(f"{estado:20s} {fam:13s} {d}  <- {m.group(0)}")
    if estado == "FALTA_INFER" and fam != "?":
        cmds.append(f'PYTHONPATH=~/np1264 taskset -c $CPUS python -u scripts_last_version/infer_test_sin_control_fondo.py --model {fam} --ckpt "{d}/best.pt" --capped_dir "{m.group(0)}" --split test --N 8192 --device cuda --teeth "d11:1,d21:8,d22:9" --out_dir "outputs/inference_sin_cap/aug_aligned_s42/{os.path.basename(d)}" || echo "[FALLO] {d}"')
out = os.path.expanduser("~/cmds_infer_s42.sh")
open(out, "w").write("#!/usr/bin/env bash\ncd ~/Tesis_Amaro\nCPUS=\"${CPUS:-0,1,2,3,4,5,6,7,8,9,10,11,12,14,15}\"\n" + "\n".join(cmds) + "\n")
print(f"\n{len(cmds)} comando(s) escritos en {out} (no se ejecutó nada)")
