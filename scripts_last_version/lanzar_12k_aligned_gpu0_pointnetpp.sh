#!/usr/bin/env bash
# PointNet++ | 12000 puntos | aleatorio (fondo cap 0.8) | aumentacion corregida (ALIGNED) | particion 42 | GPU 0
# Hiperparametros = pointnetpp_cmd de cola_maestra_v3.sh. No pisa carpetas existentes.
cd "$HOME/Tesis_Amaro" || exit 1
PYBIN="/home/htaucare/miniconda3/envs/enviroment/bin/python"
export PATH="$(dirname "$PYBIN"):$PATH"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$HOME/np1264${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA="data/Teeth_3ds/fixed_split/12000/random_upper_only_seed42_aug2_ALIGNED"
OUT="outputs/pointnetpp/aug_aligned_check/exp04_cap08_aug2_aligned_12000"
LOGD="$HOME/logs_entrenamientos_finales"; mkdir -p "$LOGD"; LOG="$LOGD/pointnetpp_12000_aligned_p42_gpu0.log"
[[ -e "$OUT" ]] && { echo "YA EXISTE $OUT; no se pisa"; exit 1; }
echo "inicio $(date '+%F %T') GPU $CUDA_VISIBLE_DEVICES" | tee -a "$LOG"
taskset -c 0-12,14,15 "$PYBIN" -u scripts_last_version/pointnetpp_classic_final_v1_patch.py --data_dir "$DATA" --out_dir "$OUT" \
  --epochs 120 --batch_size 8 --lr 0.0003 --weight_decay 0.0001 --dropout 0.5 --num_workers 4 \
  --infer_num_workers 0 --device cuda --grad_clip 1.0 --d21_internal 8 --bg_index 0 --bg_weight 0.03 \
  --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both --neighbor_every 1 --seed 42 \
  --sa1_npoint 1024 --sa1_radius 0.1 --sa1_nsample 32 --sa2_npoint 256 --sa2_radius 0.2 --sa2_nsample 32 \
  --sa3_npoint 64 --sa3_radius 0.4 --sa3_nsample 32 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "fin $(date '+%F %T') codigo=$rc" | tee -a "$LOG"
