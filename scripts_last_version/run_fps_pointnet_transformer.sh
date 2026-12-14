#!/usr/bin/env bash
# =============================================================================
# run_fps_pointnet_transformer.sh - FPS (aumentacion alineada, cap 0.8), 5 particiones, PointNet y PN-Transformer
# (propuesta 2-dic-2026). Completa la Tabla 6.7, que hoy solo tiene DGCNN y PointNet++.
#
# Mismos datasets que la Tabla 6.7 (fps_multiseed_splitseed{S}_subseed42_aug2_v1) y MISMOS comandos de entrenamiento
# que run_multisplit_gpu1.sh y run_kfold.sh (copia literal). Semilla de entrenamiento 42; cambia la particion.
# Metrica de la tesis (test_metrics_filtered.json). La estricta/estandar se calcula despues con run_infer_fps.sh (usa best.pt).
#
# Desde ~/Tesis_Amaro:
#   1) Ver el plan:  DRY=1 bash scripts_last_version/run_fps_pointnet_transformer.sh
#   2) Lanzar (si la GPU esta ocupada por otra cola, espera sola el cerrojo y arranca cuando termine):
#      CPUS=4,5,6,7,8,9,10,11,12,14,15
#      setsid nohup taskset -c $CPUS bash scripts_last_version/run_fps_pointnet_transformer.sh > ~/logs_fps_pn_t_master.log 2>&1 &
# Variables: GPU=0  MODELS="pointnet transformer"  SPLITS="1 7 21 42 100"  STOP_AT="2026-12-05 08:00"  WAIT=1  DRY=1
# SEGURIDAD: no borra ni mueve nada; solo crea carpetas nuevas; salta lo que ya tiene test_metrics_filtered.json;
# no toca una carpeta de salida con archivos sin terminar (INCOMPLETO_PREVIO); usa el MISMO cerrojo por GPU
# ($HOME/logs_multisplit/.lock_gpuN) que run_multisplit_gpu1.sh y run_kfold.sh, asi que nunca corre a la vez que ellos.
# =============================================================================
set -u
GPU="${GPU:-0}"; MODELS="${MODELS:-pointnet transformer}"; SPLITS="${SPLITS:-1 7 21 42 100}"
STOP_AT="${STOP_AT:-}"; DRY="${DRY:-0}"; WAIT="${WAIT:-1}"
SCRIPTS="${SCRIPTS:-scripts_last_version}"
LOGS="${LOGS:-$HOME/logs_fps_pn_t}"; mkdir -p "$LOGS"
LOCKDIR="${LOCKDIR:-$HOME/logs_multisplit}"; mkdir -p "$LOCKDIR"
export PYTHONPATH="$HOME/np1264${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU"
D8="data/Teeth_3ds/fixed_split/8192"

used=""
if [[ "$DRY" != 1 ]]; then
  exec 9>"$LOCKDIR/.lock_gpu${GPU}"
  if ! flock -n 9; then
    if [[ "$WAIT" == 1 ]]; then echo "[$(date '+%F %H:%M')] GPU $GPU ocupada por otra cola: espero el cerrojo..."; flock 9
    else echo "Ya hay una cola corriendo en la GPU $GPU (cerrojo $LOCKDIR/.lock_gpu${GPU}). No lanzo otra."; exit 1; fi
  fi
  echo "[$(date '+%F %H:%M')] cerrojo de la GPU $GPU obtenido"
  for i in $(seq 1 30); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | head -1 | tr -d ' ')
    [[ -z "$used" || ! "$used" =~ ^[0-9]+$ || "$used" -le 1500 ]] && break
    echo "[$(date '+%H:%M')] la GPU $GPU usa ${used} MiB; espero 1 min ($i/30)"; sleep 60
  done
  if [[ -n "$used" && "$used" =~ ^[0-9]+$ && "$used" -gt 1500 ]]; then echo "La GPU $GPU sigue usando ${used} MiB: no lanzo."; exit 1; fi
fi
STOP_EPOCH=""
[[ -n "$STOP_AT" ]] && { STOP_EPOCH=$(date -d "$STOP_AT" +%s) || { echo "STOP_AT invalido: $STOP_AT"; exit 1; }; }
fits() { [[ -z "$STOP_EPOCH" ]] && return 0; (( $(date +%s) + $1 * 60 <= STOP_EPOCH )); }

# --- comandos de entrenamiento: COPIA LITERAL de run_multisplit_gpu1.sh / run_kfold.sh ---
pointnet_cmd() { python -u "$SCRIPTS/pointnet_classic_final_v8_patch.py" --data_dir "$1" --out_dir "$2" \
  --epochs 120 --batch_size 16 --lr 0.0003 --weight_decay 0.0001 --dropout 0.5 --num_workers 4 --device cuda --use_amp \
  --grad_clip 1.0 --d21_internal 8 --bg_index 0 --bg_weight 0.03 --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both \
  --neighbor_every 1 --seed 42; }
transformer_cmd() { python -u "$SCRIPTS/pointnettransformer_classic_final_v5_patch.py" --data_dir "$1" --out_dir "$2" \
  --epochs 120 --batch_size 4 --lr 0.0002 --weight_decay 0.0001 --num_workers 4 --device cuda --seed 42 \
  --use_amp --grad_clip 1.0 --bg_index 0 --bg_weight 0.03 --d21_internal 8 \
  --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both --neighbor_every 1 \
  --d_model 256 --embed_hidden 128 --depth 4 --nhead 8 --dim_feedforward 512 --dropout 0.05 \
  --head_hidden 256 --head_dropout 0.05 --use_pos_mlp --pos_hidden 128 --norm_first --activation gelu \
  --token_subsample 2048 --prop_k 3 --prop_chunk 2048; }

# modelo -> carpeta de salida | subcarpeta | funcion | minutos estimados (propuesta: 0.32-0.40 h y 1.0-1.1 h medidos con aleatorio)
model_info() { case "$1" in
  pointnet)    echo "outputs/pointnet_classic/pointnet_real_splits_FPS_v1 exp03_best_config pointnet_cmd 25";;
  transformer) echo "outputs/pointnettransformer/pointnettransformer_real_splits_FPS_v1 exp13_best_config transformer_cmd 70";;
  *) return 1;; esac; }

complete() { [[ -f "$1/X_train.npz" && -f "$1/X_val.npz" && -f "$1/X_test.npz" && -f "$1/Y_train.npz" && -f "$1/Y_val.npz" && -f "$1/Y_test.npz" ]]; }
status() { # $1=data $2=out
  [[ -f "$2/test_metrics_filtered.json" ]] && { echo HECHO; return; }
  complete "$1" || { echo SIN_DATASET; return; }
  pgrep -f -- "augmentation_and_split.*--out_dir ${1}( |\$)" >/dev/null 2>&1 && { echo EN_CONSTRUCCION; return; }
  [[ -d "$2" && -n "$(ls -A "$2" 2>/dev/null)" ]] && { echo INCOMPLETO_PREVIO; return; }
  echo FALTA
}

RESULTS=()
echo "GPU=$GPU MODELS='$MODELS' SPLITS='$SPLITS' STOP_AT=${STOP_AT:-sin limite} DRY=$DRY inicio $(date '+%F %H:%M')"
for m in $MODELS; do
  info=$(model_info "$m") || { echo "modelo desconocido: $m"; continue; }
  read -r fam sub fn est <<<"$info"
  for s in $SPLITS; do
    data="$D8/fps_multiseed_splitseed${s}_subseed42_aug2_v1"
    out="$fam/$sub/splitseed${s}_trainseed42"
    id="${m}_fps_splitseed${s}"
    st=$(status "$data" "$out")
    printf '%-18s %-26s %s\n' "$st" "$id" "$out"
    if [[ "$st" == HECHO ]]; then RESULTS+=("$id HECHO"); continue; fi
    if [[ "$st" != FALTA ]]; then RESULTS+=("$id $st (omitido)"); continue; fi
    [[ "$DRY" == 1 ]] && { RESULTS+=("$id FALTARIA (~${est} min)"); continue; }
    if ! fits "$est"; then RESULTS+=("$id OMITIDO (sin tiempo antes de STOP_AT)"); continue; fi
    echo "=== [$id] $(date '+%F %H:%M') est ~${est} min -> $out"
    t0=$(date +%s); mkdir -p "$out"
    "$fn" "$data" "$out" 2>&1 | tee "$LOGS/${id}_train.log"
    mins=$(( ($(date +%s) - t0) / 60 ))
    if [[ -f "$out/test_metrics_filtered.json" ]]; then RESULTS+=("$id OK (${mins} min)")
    else RESULTS+=("$id FALLO/INCOMPLETO (${mins} min) -> $LOGS/${id}_train.log"); fi
  done
done
echo; echo "================ RESUMEN $(date '+%F %H:%M') ================"; printf '%s\n' "${RESULTS[@]}"
