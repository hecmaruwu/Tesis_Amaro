#!/usr/bin/env bash
# =============================================================================
# run_pointnet_tanda_gpu1.sh  -  PointNet en los 3 datasets nuevos, en secuencia
#
# Correr desde ~/Tesis_Amaro (la carpeta que tiene data/ y outputs/), dentro de tmux:
#   bash scripts_last_version/run_pointnet_tanda_gpu1.sh 2>&1 | tee ~/log_tanda_pointnet.log
#
# Jobs:
#   A  8192  natural (sin cap)  + aug alineado   -> exp03_natural_aug2_aligned
#   B  12000 cap_bg 0.8         + aug alineado   -> exp03_cap08_aug2_aligned_12000
#   C  12000 natural (sin cap)  + aug alineado   -> exp03_natural_aug2_aligned_12000
#
# Variables opcionales:
#   GPU=1      gpu (default 1)
#   SEED=42    semilla de entrenamiento (para multiseed luego: SEED=43 bash ...)
#              si SEED != 42 se agrega _seedXX al nombre de la carpeta de salida
#   ONLY="A C" solo esos jobs      SKIP="B" saltar esos jobs
#   INFER=0    no correr la inferencia estandar al final de cada job
#   DRY=1      solo muestra lo que haria
#
# Si un job ya tiene test_metrics_filtered.json se salta el entrenamiento.
# Un job que falla NO detiene la tanda.
# =============================================================================
set -u
GPU="${GPU:-1}"
SEED="${SEED:-42}"
ONLY="${ONLY:-}"
SKIP="${SKIP:-}"
INFER="${INFER:-1}"
DRY="${DRY:-0}"

SCRIPTS="${SCRIPTS:-scripts_last_version}"
LOGS="${LOGS:-$HOME/logs_tanda_pointnet}"
mkdir -p "$LOGS"

export PYTHONPATH="$HOME/np1264${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU"

SUF=""; [[ "$SEED" != "42" ]] && SUF="_seed${SEED}"
OUTBASE="outputs/pointnet_classic/aug_aligned_check"
D8="data/Teeth_3ds/fixed_split/8192"
D12="data/Teeth_3ds/fixed_split/12000"

RESULTS=()
in_list() { local x="$1"; shift; for y in $*; do [[ "$x" == "$y" ]] && return 0; done; return 1; }

infer() { # $1=out_run $2=data $3=N
  [[ "$INFER" == 1 ]] || return 0
  local best="$1/best.pt"
  [[ -f "$best" ]] || { echo "[infer] no existe $best (se omite)"; return 0; }
  local dest="outputs/inference_sin_cap/aug_aligned_check/$(basename "$1")"
  [[ -f "$dest/summary.md" ]] && { echo "[infer] ya existe $dest"; return 0; }
  python -u "$SCRIPTS/infer_test_sin_control_fondo.py" --model pointnet --ckpt "$best" \
    --capped_dir "$2" --split test --N "$3" --out_dir "$dest" --device cuda \
    --teeth "d11:1,d21:8,d22:9" || echo "[infer] FALLO inferencia de $1 (revisar log)"
}

run_pointnet() { # ID DATA OUT N
  local id="$1" data="$2" out="$3" n="$4"
  if [[ -n "$ONLY" ]] && ! in_list "$id" "$ONLY"; then return 0; fi
  if [[ -n "$SKIP" ]] && in_list "$id" "$SKIP"; then RESULTS+=("$id SALTADO"); return 0; fi
  if [[ ! -f "$data/X_train.npz" ]]; then
    echo "[$id] falta dataset $data -> omitido"; RESULTS+=("$id OMITIDO (sin dataset)"); return 0
  fi
  if [[ -f "$out/test_metrics_filtered.json" ]]; then
    echo "[$id] ya entrenado ($out) -> solo inferencia"
    [[ "$DRY" == 1 ]] || infer "$out" "$data" "$n"
    RESULTS+=("$id YA ESTABA HECHO"); return 0
  fi
  echo "=== [$id] $(date '+%H:%M')  N=$n  seed=$SEED  data=$data  out=$out"
  if [[ "$DRY" == 1 ]]; then RESULTS+=("$id (dry-run)"); return 0; fi
  local t0=$(date +%s)
  mkdir -p "$out"
  python -u "$SCRIPTS/pointnet_classic_final_v8_patch.py" --data_dir "$data" --out_dir "$out" \
    --epochs 120 --batch_size 16 --lr 0.0003 --weight_decay 0.0001 --dropout 0.5 \
    --num_workers 4 --device cuda --use_amp --grad_clip 1.0 --d21_internal 8 --bg_index 0 \
    --bg_weight 0.03 --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both --neighbor_every 1 \
    --seed "$SEED" 2>&1 | tee "$LOGS/${id}${SUF}_train.log"
  local mins=$(( ($(date +%s) - t0) / 60 ))
  if [[ -f "$out/test_metrics_filtered.json" ]]; then
    infer "$out" "$data" "$n" 2>&1 | tee "$LOGS/${id}${SUF}_infer.log"
    RESULTS+=("$id OK (${mins} min)")
  else
    RESULTS+=("$id FALLO/INCOMPLETO (${mins} min) -> ver $LOGS/${id}${SUF}_train.log")
  fi
}

echo "GPU=$GPU SEED=$SEED inicio $(date '+%F %H:%M')"

run_pointnet A "$D8/random_upper_only_seed42_aug2_ALIGNED_NATURAL"  "$OUTBASE/exp03_natural_aug2_aligned${SUF}"        8192
run_pointnet B "$D12/random_upper_only_seed42_aug2_ALIGNED"         "$OUTBASE/exp03_cap08_aug2_aligned_12000${SUF}"   12000
run_pointnet C "$D12/random_upper_only_seed42_aug2_ALIGNED_NATURAL" "$OUTBASE/exp03_natural_aug2_aligned_12000${SUF}" 12000

echo
echo "================ RESUMEN $(date '+%F %H:%M') ================"
printf '%s\n' "${RESULTS[@]}"
echo "Logs en $LOGS ; inferencias en outputs/inference_sin_cap/aug_aligned_check/"
