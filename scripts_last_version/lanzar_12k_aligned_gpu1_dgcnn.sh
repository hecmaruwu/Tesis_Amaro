#!/usr/bin/env bash
# DGCNN | 12000 puntos | aleatorio (fondo cap 0.8) | aumentacion corregida (ALIGNED) | particion 42 | GPU 1
# Hiperparametros = dgcnn_cmd de cola_maestra_v3.sh (BS y AMP se pueden cambiar por variable si falta memoria).
cd "$HOME/Tesis_Amaro" || exit 1
PYBIN="/home/htaucare/miniconda3/envs/enviroment/bin/python"
export PATH="$(dirname "$PYBIN"):$PATH"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$HOME/np1264${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BS="${BS:-8}"; AMP="${AMP:-}"
DATA="data/Teeth_3ds/fixed_split/12000/random_upper_only_seed42_aug2_ALIGNED"
OUT="outputs/dgcnn/aug_aligned_check/exp05_cap08_aug2_aligned_12000"
LOGD="$HOME/logs_entrenamientos_finales"; mkdir -p "$LOGD"; LOG="$LOGD/dgcnn_12000_aligned_p42_gpu1.log"
[[ -e "$OUT" ]] && { echo "YA EXISTE $OUT; no se pisa"; exit 1; }
echo "inicio $(date '+%F %T') GPU $CUDA_VISIBLE_DEVICES BS=$BS AMP=$AMP" | tee -a "$LOG"
taskset -c 0-12,14,15 "$PYBIN" -u scripts_last_version/train_dgcnn_classic_only_fixed_v9_patch.py --data_dir "$DATA" --out_dir "$OUT" \
  --epochs 120 --batch_size "$BS" $AMP --lr 0.0002 --weight_decay 0.0001 --dropout 0.5 --num_workers 6 \
  --infer_num_workers 0 --device cuda --grad_clip 1.0 --k 20 --emb_dims 768 --knn_chunk_size 1024 \
  --bg_class 0 --bg_weight 0.03 --d21_internal 8 --neighbor_teeth d11:1,d22:9 \
  --neighbor_eval_split both --neighbor_every 1 --seed 42 --normalize 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "fin $(date '+%F %T') codigo=$rc" | tee -a "$LOG"
