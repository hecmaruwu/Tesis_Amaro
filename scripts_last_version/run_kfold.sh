#!/usr/bin/env bash
# =============================================================================
# run_kfold.sh - k-fold POR PACIENTE (propuesta 1-dic-2026). Dos modos:
#
#   MODE=build  (solo CPU)  pasa cada merged de fold (los crea 06_make_kfold.py) por el MISMO constructor de la tesis:
#                           random, aug x2 alineada, --ensure_coverage, --use_safe_resume; cap 0.8 (cap08) y/o natural (nat)
#   MODE=train  (GPU)       entrena y evalua modelos x folds con los MISMOS hiperparametros y la MISMA semilla (42) que
#                           run_multisplit_gpu1.sh; despues corre infer_test_sin_control_fondo.py (tesis + estricta + estandar)
#
# Orden de trabajo (desde ~/Tesis_Amaro):
#   0) (merged antiguo SIN index_*.csv) python scripts_last_version/recuperar_nombres_casos.py --root <processed_struct.../upper> \
#          --merged_dir data/Teeth_3ds/merged_200000_safe_excl_wisdom_upper_only_splitseed42 --seed 42 --out_dir ~/trazabilidad_splitseed42
#   1) python scripts_definitivos/06_make_kfold.py --src_merged data/Teeth_3ds/merged_200000_safe_excl_wisdom_upper_only_splitseed42 \
#          --index_dir ~/trazabilidad_splitseed42 --out_root data/Teeth_3ds --k 5 --seed 42 --dry_run   # ver el plan; luego sin --dry_run
#   2) DRY=1 MODE=build bash scripts_last_version/run_kfold.sh        # ver que construiria
#      MODE=build nohup taskset -c $CPUS bash scripts_last_version/run_kfold.sh > ~/logs_kfold_build_master.log 2>&1 &
#   3) GPU=0 MODELS="pointnet" FOLDS="0" DRY=1 bash scripts_last_version/run_kfold.sh   # plan; luego quitar DRY (PILOTO: un fold)
#
# Variables:  MODE=train|build  GPU=0  MODELS="pointnet transformer"  (opciones: pointnet transformer pointnetpp dgcnn)
#             FOLDS="0 1 2 3 4"  BGS="cap08"  (opciones: cap08 nat)  STOP_AT="2026-12-04 08:00"  INFER=1  DRY=1  FORCE=1
#             K=5  KSEED=42  SCRIPTS=scripts_last_version  LOGS=$HOME/logs_kfold  LOCKDIR=$HOME/logs_multisplit
# SEGURIDAD: no borra ni mueve nada; solo crea carpetas nuevas (outputs/*/kfold5/..., outputs/inference_sin_cap/kfold5/...).
# Salta lo que ya tiene test_metrics_filtered.json, lo que no tiene dataset completo o sigue en construccion, y NO toca
# una carpeta de salida que ya tenga archivos pero no este terminada (INCOMPLETO_PREVIO). El cerrojo por GPU es el MISMO
# de run_multisplit_gpu1.sh ($LOCKDIR/.lock_gpuN): no pueden correr las dos colas en la misma GPU. En MODE=train se
# niega a lanzar si la GPU ya tiene mas de 1500 MiB en uso (FORCE=1 para ignorarlo).
# =============================================================================
set -u
MODE="${MODE:-train}"; GPU="${GPU:-0}"; MODELS="${MODELS:-pointnet transformer}"; BGS="${BGS:-cap08}"
K="${K:-5}"; KSEED="${KSEED:-42}"; KTAG="kfold${K}seed${KSEED}"
FOLDS="${FOLDS:-$(seq -s ' ' 0 $((K-1)))}"
STOP_AT="${STOP_AT:-}"; DRY="${DRY:-0}"; INFER="${INFER:-1}"; FORCE="${FORCE:-0}"
SCRIPTS="${SCRIPTS:-scripts_last_version}"
LOGS="${LOGS:-$HOME/logs_kfold}"; mkdir -p "$LOGS"
LOCKDIR="${LOCKDIR:-$HOME/logs_multisplit}"; mkdir -p "$LOCKDIR"
export PYTHONPATH="$HOME/np1264${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D8="data/Teeth_3ds/fixed_split/8192"; N=8192
MERGED="data/Teeth_3ds/merged_200000_safe_excl_wisdom_upper_only_${KTAG}"
case "$MODE" in train|build) ;; *) echo "MODE debe ser train o build (recibi: $MODE)"; exit 1;; esac
if [[ "$MODE" == build ]]; then export CUDA_VISIBLE_DEVICES=""; else export CUDA_VISIBLE_DEVICES="$GPU"; fi

if [[ "$DRY" != 1 ]]; then
  if [[ "$MODE" == train ]]; then
    exec 9>"$LOCKDIR/.lock_gpu${GPU}"
    flock -n 9 || { echo "Ya hay una cola corriendo en la GPU $GPU (cerrojo $LOCKDIR/.lock_gpu${GPU}). No lanzo otra."; exit 1; }
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | head -1 | tr -d ' ')
    if [[ "$FORCE" != 1 && -n "$used" && "$used" =~ ^[0-9]+$ && "$used" -gt 1500 ]]; then
      echo "La GPU $GPU ya usa ${used} MiB: no lanzo (FORCE=1 para ignorarlo)."; exit 1; fi
  else
    exec 9>"$LOGS/.lock_build_kfold"
    flock -n 9 || { echo "Ya hay un constructor de k-fold corriendo (cerrojo $LOGS/.lock_build_kfold). No lanzo otro."; exit 1; }
  fi
fi
STOP_EPOCH=""
[[ -n "$STOP_AT" ]] && { STOP_EPOCH=$(date -d "$STOP_AT" +%s) || { echo "STOP_AT invalido: $STOP_AT"; exit 1; }; }
fits() { [[ -z "$STOP_EPOCH" ]] && return 0; (( $(date +%s) + $1 * 60 <= STOP_EPOCH )); }
bg_info() { # $1=cap08|nat -> sufijo de dataset | etiqueta | flag de cap
  case "$1" in cap08) echo "aug2_ALIGNED cap08 --cap_bg=0.8";; nat) echo "aug2_ALIGNED_NATURAL natural NONE";; *) return 1;; esac; }

# --- comandos de entrenamiento: COPIA LITERAL de run_multisplit_gpu1.sh (una prueba comprueba que siguen iguales) ---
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
pointnetpp_cmd() { python -u "$SCRIPTS/pointnetpp_classic_final_v1_patch.py" --data_dir "$1" --out_dir "$2" \
  --epochs 120 --batch_size 8 --lr 0.0003 --weight_decay 0.0001 --dropout 0.5 --num_workers 4 \
  --infer_num_workers 0 --device cuda --grad_clip 1.0 --d21_internal 8 --bg_index 0 --bg_weight 0.03 \
  --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both --neighbor_every 1 --seed 42 \
  --sa1_npoint 1024 --sa1_radius 0.1 --sa1_nsample 32 --sa2_npoint 256 --sa2_radius 0.2 --sa2_nsample 32 \
  --sa3_npoint 64 --sa3_radius 0.4 --sa3_nsample 32; }
dgcnn_cmd() { python -u "$SCRIPTS/train_dgcnn_classic_only_fixed_v9_patch.py" --data_dir "$1" --out_dir "$2" \
  --epochs 120 --batch_size 8 --lr 0.0002 --weight_decay 0.0001 --dropout 0.5 --num_workers 6 \
  --infer_num_workers 0 --device cuda --grad_clip 1.0 --k 20 --emb_dims 768 --knn_chunk_size 1024 \
  --bg_class 0 --bg_weight 0.03 --d21_internal 8 --neighbor_teeth d11:1,d22:9 \
  --neighbor_eval_split both --neighbor_every 1 --seed 42 --normalize; }

# modelo -> carpeta de salida | prefijo | nombre en el script de inferencia | funcion | minutos estimados
# (estimaciones = 0.875 x las de run_multisplit_gpu1.sh porque train pasa de 760 a 665 arcadas; propuesta, no medido)
model_info() { case "$1" in
  pointnet)    echo "outputs/pointnet_classic exp03 pointnet pointnet_cmd 27";;
  transformer) echo "outputs/pointnettransformer exp13 pntransformer transformer_cmd 62";;
  pointnetpp)  echo "outputs/pointnetpp exp04 pointnetpp pointnetpp_cmd 260";;
  dgcnn)       echo "outputs/dgcnn exp05 dgcnn dgcnn_cmd 370";;
  *) return 1;; esac; }

complete() { [[ -f "$1/X_train.npz" && -f "$1/X_val.npz" && -f "$1/X_test.npz" && -f "$1/Y_train.npz" && -f "$1/Y_val.npz" && -f "$1/Y_test.npz" ]]; }
status() { # $1=data $2=out
  [[ -f "$2/test_metrics_filtered.json" ]] && { echo HECHO; return; }
  complete "$1" || { echo SIN_DATASET; return; }
  pgrep -f -- "augmentation_and_split.*--out_dir ${1}( |\$)" >/dev/null 2>&1 && { echo EN_CONSTRUCCION; return; }
  [[ -d "$2" && -n "$(ls -A "$2" 2>/dev/null)" ]] && { echo INCOMPLETO_PREVIO; return; }
  echo FALTA
}
infer() { # $1=modelo $2=out $3=data
  [[ "$INFER" == 1 ]] || return 0
  [[ -f "$2/best.pt" ]] || { echo "[infer] sin best.pt en $2"; return 0; }
  local dest="outputs/inference_sin_cap/kfold${K}/$(basename "$2")"
  [[ -f "$dest/summary.md" ]] && return 0
  python -u "$SCRIPTS/infer_test_sin_control_fondo.py" --model "$1" --ckpt "$2/best.pt" --capped_dir "$3" --split test \
    --N "$N" --out_dir "$dest" --device cuda --teeth "d11:1,d21:8,d22:9" || echo "[infer] FALLO $2"
}

RESULTS=()
echo "MODE=$MODE GPU=$GPU MODELS='$MODELS' FOLDS='$FOLDS' BGS='$BGS' KTAG=$KTAG STOP_AT=${STOP_AT:-sin limite} DRY=$DRY inicio $(date '+%F %H:%M')"

if [[ "$MODE" == build ]]; then
  for bg in $BGS; do
    binfo=$(bg_info "$bg") || { echo "bg desconocido: $bg"; continue; }
    read -r suf tag capflag <<<"$binfo"
    CAP=""; [[ "$capflag" != NONE ]] && CAP="--cap_bg 0.8"
    for f in $FOLDS; do
      SRC="${MERGED}_f${f}"; OUT="$D8/random_upper_only_${KTAG}_f${f}_subseed42_${suf}"; id="build_${tag}_f${f}"
      if complete "$OUT"; then printf '%-18s %-22s %s\n' YA_EXISTIA "$id" "$OUT"; RESULTS+=("$id YA EXISTIA"); continue; fi
      if pgrep -f -- "augmentation_and_split.*--out_dir ${OUT}( |\$)" >/dev/null 2>&1; then
        echo "[$id] EN CONSTRUCCION por otro proceso: no lo toco ($OUT)"; RESULTS+=("$id EN_CONSTRUCCION (omitido)"); continue; fi
      if [[ ! -f "$SRC/X_train.npz" || ! -f "$SRC/X_test.npz" ]]; then
        echo "[$id] falta el merged de fold $SRC (correr scripts_definitivos/06_make_kfold.py)"; RESULTS+=("$id OMITIDO (sin merged)"); continue; fi
      printf '%-18s %-22s %s\n' FALTA "$id" "$OUT"
      [[ "$DRY" == 1 ]] && { RESULTS+=("$id (dry-run)"); continue; }
      echo "=== [$id] $(date '+%H:%M') -> $OUT"
      nice -n 10 python -u "$SCRIPTS/augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py" \
        --dataset_dir "$SRC" --out_dir "$OUT" --N "$N" --sampling_method random $CAP \
        --seed 42 --use_augmentation --augment_times 2 --ensure_coverage --use_safe_resume 2>&1 | tee -a "$LOGS/${id}.log"
      rc=${PIPESTATUS[0]}
      echo "[$id] python termino con codigo $rc el $(date '+%F %H:%M') (137=SIGKILL/OOM, 143=SIGTERM, 129=SIGHUP)" | tee -a "$LOGS/${id}.log"
      complete "$OUT" && RESULTS+=("$id OK") || RESULTS+=("$id FALLO rc=$rc -> $LOGS/${id}.log")
    done
  done
  echo; echo "================ RESUMEN $(date '+%F %H:%M') ================"; printf '%s\n' "${RESULTS[@]}"
  exit 0
fi

for m in $MODELS; do
  info=$(model_info "$m") || { echo "modelo desconocido: $m"; continue; }
  read -r fam pre minf fn est <<<"$info"
  for bg in $BGS; do
    binfo=$(bg_info "$bg") || { echo "bg desconocido: $bg"; continue; }
    read -r suf tag capflag <<<"$binfo"
    for f in $FOLDS; do
      data="$D8/random_upper_only_${KTAG}_f${f}_subseed42_${suf}"
      out="$fam/kfold${K}/${pre}_${tag}_aug2_aligned_${KTAG}_f${f}"
      id="${m}_${tag}_${KTAG}_f${f}"
      st=$(status "$data" "$out")
      printf '%-18s %-34s %s\n' "$st" "$id" "$out"
      if [[ "$st" == HECHO ]]; then RESULTS+=("$id HECHO"); [[ "$DRY" == 1 ]] || infer "$minf" "$out" "$data"; continue; fi
      if [[ "$st" != FALTA ]]; then RESULTS+=("$id $st (omitido)"); continue; fi
      [[ "$DRY" == 1 ]] && { RESULTS+=("$id FALTARIA (~${est} min)"); continue; }
      if ! fits "$est"; then RESULTS+=("$id OMITIDO (sin tiempo antes de STOP_AT)"); continue; fi
      echo "=== [$id] $(date '+%F %H:%M') est ~${est} min -> $out"
      t0=$(date +%s); mkdir -p "$out"
      "$fn" "$data" "$out" 2>&1 | tee "$LOGS/${id}_train.log"
      mins=$(( ($(date +%s) - t0) / 60 ))
      if [[ -f "$out/test_metrics_filtered.json" ]]; then
        infer "$minf" "$out" "$data" 2>&1 | tee "$LOGS/${id}_infer.log"; RESULTS+=("$id OK (${mins} min)")
      else RESULTS+=("$id FALLO/INCOMPLETO (${mins} min) -> $LOGS/${id}_train.log"); fi
    done
  done
done
echo; echo "================ RESUMEN $(date '+%F %H:%M') ================"; printf '%s\n' "${RESULTS[@]}"
echo "Logs: $LOGS ; inferencias: outputs/inference_sin_cap/kfold${K}/"
