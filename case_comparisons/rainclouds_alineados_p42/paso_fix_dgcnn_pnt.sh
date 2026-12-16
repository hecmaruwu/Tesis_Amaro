set -euo pipefail
cd ~/Tesis_Amaro
export PYTHONPATH="$HOME/np1264${PYTHONPATH:+:$PYTHONPATH}"
R=case_comparisons/rainclouds_alineados_p42
RUNS="pointnet_classic/aug_aligned_check/exp03_cap08_aug2_aligned pointnetpp/aug_aligned_check/exp04_cap08_aug2_aligned dgcnn/aug_aligned_check/exp05_cap08_aug2_aligned pointnettransformer/aug_aligned_check/exp13_cap08_aug2_aligned"

echo "== 1) archivos en inference/ anteriores a hoy 13:40 (esperado: 0 en cada uno)"
for r in $RUNS; do
  n=$({ find outputs/$r/inference -type f ! -newermt "2026-12-15 13:40" 2>/dev/null || true; } | wc -l)
  echo "$n  $r"
  if [ "$n" != 0 ]; then echo "ABORTO: habia archivos previos. Pegame esta salida."; find outputs/$r/inference -type f ! -newermt "2026-12-15 13:40" | head; exit 1; fi
done

echo "== 2) aparto (mv, no borro) las exportaciones invalidas de DGCNN y PN-Transformer"
for r in dgcnn/aug_aligned_check/exp05_cap08_aug2_aligned pointnettransformer/aug_aligned_check/exp13_cap08_aug2_aligned; do
  [ -d outputs/$r/inference_INVALIDO_20261215 ] || mv outputs/$r/inference outputs/$r/inference_INVALIDO_20261215
done

echo "== 3) copia corregida del exportador + config (PN-T con su clase correcta)"
python - <<'EOF'
import os,json
H=os.path.expanduser('~/Tesis_Amaro'); R=H+'/case_comparisons/rainclouds_alineados_p42/'
s=open(H+'/run_experiments/export_predictions_from_best_models_v1_fix.py',encoding='utf-8').read()
old='        elif "model_state_dict" in ckpt:'
assert s.count(old)==1
s=s.replace(old,'        elif "model_state" in ckpt:\n            state = ckpt["model_state"]\n'+old)
dst=R+'export_predictions_ALINEADOS.py'
if not os.path.exists(dst): open(dst,'w',encoding='utf-8').write(s)
cfg=json.load(open(R+'config_export_all.json'))['models']
fix=[]
for c in cfg:
    if c['name'] in ('dgcnn','pointnettransformer'):
        if c['name']=='pointnettransformer': c['class_name']='PointNetTransformerSegFast'
        fix.append(c)
assert len(fix)==2
json.dump({'models':fix},open(R+'config_export_dgcnn_pnt.json','w'),indent=2)
print('ok')
EOF

echo "== 4) exportar DGCNN y PN-Transformer (CPU, nice, cores 1-8)"
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" nice -n 19 taskset -c 1-8 python -u $R/export_predictions_ALINEADOS.py --config_json $R/config_export_dgcnn_pnt.json --device cpu --split test --max_examples -1 2>&1 | tee $R/log_export_dgcnn_pnt.txt | grep -E "MODEL|clase usada|checkpoint load|FINAL|ERROR"
if [ "$(grep -c 'checkpoint load: strict=True' $R/log_export_dgcnn_pnt.txt)" != 2 ] || ! grep -q "errors=0" $R/log_export_dgcnn_pnt.txt; then echo "ABORTO: algun checkpoint no cargo con strict=True. NO uses estos resultados. Pegame las lineas de arriba."; exit 1; fi
for r in $RUNS; do echo -n "casos exportados $r: "; tail -n +2 outputs/$r/inference/inference_manifest.csv | wc -l; done

echo "== 5) rainclouds (puede tardar unos minutos)"
nice -n 19 taskset -c 0 python -u $R/select_cases_metric_distribution_ALINEADOS.py --out_dir $R/metric_case_selection_ALINEADOS_d21_f1 --rank_metric d21_f1 --num_classes 15 --bg 0 --d21 8 --metric_plots "f1_macro,iou_macro,d21_f1,d21_iou,acc_no_bg" > $R/log_rainclouds.txt 2>&1 || { tail -15 $R/log_rainclouds.txt; exit 1; }
tail -3 $R/log_rainclouds.txt

echo "== 6) verificacion contra Tabla 6.4 (fila Con aug., particion 42)"
python - <<'EOF'
import csv,collections,os
H=os.path.expanduser('~/Tesis_Amaro')
rows=list(csv.DictReader(open(H+'/case_comparisons/rainclouds_alineados_p42/metric_case_selection_ALINEADOS_d21_f1/per_case_metrics_all_models.csv')))
exp={'PointNet':(.915,.880,.954,.918),'PointNetPP':(.931,.905,.966,.934),'DGCNN':(.932,.911,.963,.937),'PointNetTransformer':(.894,.844,.934,.882)}
by=collections.defaultdict(list)
for r in rows: by[r['model']].append(r)
for m,rs in by.items():
    mean=lambda k:sum(float(x[k]) for x in rs)/len(rs)
    d=[abs(mean(k)-e) for k,e in zip(['f1_macro','iou_macro','d21_f1','d21_iou'],exp[m])]
    print(f"{m:20s} n={len(rs)}", ' '.join(f"{k}={mean(k):.3f}(tab {e:.3f})" for k,e in zip(['f1_macro','iou_macro','d21_f1','d21_iou'],exp[m])), '->', 'OK' if max(d)<=0.003 and len(rs)==89 else 'REVISAR')
EOF

echo "== 7) copia de las 4 imagenes"
mkdir -p $R/PARA_TESIS
cp -n $R/metric_case_selection_ALINEADOS_d21_f1/plots/raincloud_transform_raw_{d21_f1,d21_iou,f1_macro,iou_macro}.png $R/PARA_TESIS/
ls -la $R/PARA_TESIS
echo "IMAGENES EN: $HOME/Tesis_Amaro/$R/PARA_TESIS"
