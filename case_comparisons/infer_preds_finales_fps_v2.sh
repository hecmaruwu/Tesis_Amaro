#!/usr/bin/env bash
# Inferencia de los 4 modelos FINALES (FPS 8192 + aug correcta, split 42, trainseed 42) guardando predicciones por punto.
# Solo escribe en outputs/inference_sin_cap/fps5_preds/ (carpeta nueva). No toca nada existente.
cd ~/Tesis_Amaro || exit 1; export PYTHONPATH="$HOME/Tesis_Amaro/scripts_last_version"
command -v conda >/dev/null || for c in ~/miniconda3 ~/anaconda3 ~/miniforge3; do [ -f "$c/etc/profile.d/conda.sh" ] && source "$c/etc/profile.d/conda.sh" && break; done
eval "$(conda shell.bash hook)" && conda activate enviroment || { echo "no pude activar enviroment"; exit 1; }
D=data/Teeth_3ds/fixed_split/8192/fps_multiseed_splitseed42_subseed42_aug2_v1
ROOT=outputs/inference_sin_cap/fps5_preds
mkdir -p "$ROOT"
CPUS=$(python -c "import os;print(','.join(str(c) for c in sorted(os.sched_getaffinity(0)) if c!=13))")
free_mb(){ nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }
pick_gpu(){ for g in ${PREF_GPUS:-0 1}; do f=$(free_mb "$g"); if [ "${f:-0}" -ge 6000 ]; then echo "$g"; return; fi; done; }
declare -A EXP=([dgcnn]=0.9418 [pointnetpp]=0.9329 [pointnet]=0.9155 [transformer]=0.8919)
for T in \
 "pointnet|outputs/pointnet_classic/pointnet_real_splits_FPS_v1/exp03_best_config/splitseed42_trainseed42/best.pt|pointnet" \
 "pntransformer|outputs/pointnettransformer/pointnettransformer_real_splits_FPS_v1/exp13_best_config/splitseed42_trainseed42/best.pt|transformer" \
 "pointnetpp|outputs/pointnetpp/pointnetpp_real_splits_FPS_v2/exp04_best_config/splitseed42_trainseed42/best.pt|pointnetpp" \
 "dgcnn|outputs/dgcnn/dgcnn_real_splits_FPS_v1/exp06_best_config/splitseed42_trainseed42/best.pt|dgcnn"; do
  IFS='|' read -r M CK TAG <<< "$T"
  OUT="$ROOT/${TAG}_splitseed42_trainseed42"
  echo; echo "=== $TAG ($(date +%H:%M:%S))"
  [ -f "$CK" ] || { echo "FALTA $CK -> salto"; continue; }
  if [ -f "$OUT/preds_ref_capped.npz" ]; then echo "ya hecho, salto"; continue; fi
  if [ -e "$OUT" ]; then mv "$OUT" "${OUT}_incompleto_$(date +%H%M%S)"; echo "había una carpeta incompleta: la renombré"; fi
  G=""; for i in $(seq 1 20); do G=$(pick_gpu); [ -n "$G" ] && break; echo "sin GPU con >=6 GB libres, espero 60 s ($i/20)"; sleep 60; done
  [ -n "$G" ] || { echo "no hubo GPU libre -> salto $TAG"; continue; }
  echo "GPU usada: $G (libres: $(free_mb $G) MiB)"
  CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 nice -n 10 taskset -c "$CPUS" python case_comparisons/infer_test_sin_control_fondo_tolist.py --scripts_dir scripts_last_version --model "$M" --ckpt "$CK" --capped_dir "$D" --split test --N 8192 --teeth d11:1,d21:8,d22:9 --device cuda --torch_seed 42 --save_preds --out_dir "$OUT" > "${OUT}.log" 2>&1
  GOT=$(grep -o 'F1macro=[0-9.]*' "${OUT}.log" | tail -1 | cut -d= -f2)
  [ -n "$GOT" ] || { echo "SIN RESULTADO, mira: tail -20 ${OUT}.log"; continue; }
  V=$(awk -v a="$GOT" -v b="${EXP[$TAG]}" 'BEGIN{d=a-b; if(d<0)d=-d; print (d<=0.002)?"OK":"REVISAR"}')
  echo "F1 macro obtenido $GOT | esperado ${EXP[$TAG]} -> $V"
  [ -f "$OUT/preds_ref_capped.npz" ] && python -c "import numpy as np,sys; d=np.load(sys.argv[1]); print('preds guardadas: pred',d['pred'].shape,'gt',d['gt'].shape)" "$OUT/preds_ref_capped.npz"
done
echo; echo "=== FIN ($(date +%H:%M:%S))"; ls -la "$ROOT"/*/preds_ref_capped.npz
