#!/usr/bin/env bash
# =============================================================================
# cola_gpu0_maestra.sh - UNA sola cola, ordenada por importancia, con todo lo que falta entrenar en la GPU 0
# (propuesta 3-dic-2026). Vuelve a mirar el disco despues de cada corrida: lo que ya esta hecho se salta, lo que
# espera un dataset en construccion se retoma solo cuando el dataset queda completo.
#
# Orden (lo mas vital primero):
#   1 inferencia estricta/estandar de los 20 checkpoints FPS (Tabla 6.7)        ~0.7 h
#   2 semillas de entrenamiento 43 y 44 de DGCNN y PN++ (particion 1)           ~25 h
#   3 k-fold por paciente de PointNet++ (run_kfold.sh)                           ~26 h
#   4 sin aumentacion, aleatorio 8192, particiones 1/7/21/100, cap y natural     ~38 h
#   5 k-fold por paciente de DGCNN (run_kfold.sh)                                ~31 h
#   6 12000 puntos, PointNet y PN-Transformer, aleatorio alineado, cap y natural ~12 h
#   7-9 FPS 8192: cap sin aug (4 modelos), natural sin aug y natural con aug (PointNet, PN-T, PN++)
#   10 12000 puntos con PointNet y PN-T: el resto de combinaciones
#   11 extras si sobra tiempo (DGCNN FPS natural sin aug)
# Las duraciones son estimadas (medidas en corridas previas o escaladas); cada corrida nueva guarda su inferencia
# estricta/estandar en outputs/inference_sin_cap/matriz_v2/ (INFER=1).
#
# Desde ~/Tesis_Amaro:  DRY=1 bash scripts_last_version/cola_gpu0_maestra.sh          (plan con horas y fechas, no entrena)
#   STOP_AT="2026-12-13 12:00" taskset -c 9,10,11,12,14,15 bash scripts_last_version/cola_gpu0_maestra.sh 2>&1 | tee -a ~/logs_cola_gpu0_master.log
# v2 (3-dic): SKIP_RE='regex' omite las corridas cuyo id coincida (para repartir el trabajo entre dos GPUs; vacio = igual que la v1).
# v3 (9-dic): las corridas de 12000 puntos llevan _N12000 en el nombre de su carpeta de salida (antes compartian carpeta con las de 8192 y se daban por HECHAS sin entrenar).
# Variables: GPU=0  STOP_AT="AAAA-MM-DD HH:MM" (no empieza corridas que no terminen antes)  INFER=1  DRY=1
# SEGURIDAD: no borra ni mueve nada; solo crea carpetas nuevas (outputs/*/matriz_v2, outputs/*/seed_replicas,
# outputs/inference_sin_cap/*); no toca una carpeta de salida con archivos sin terminar (INCOMPLETO_PREVIO); cada corrida se
# intenta UNA vez por lanzamiento; usa el MISMO cerrojo por GPU ($HOME/logs_multisplit/.lock_gpuN) que el resto de las colas.
# =============================================================================
set -u
GPU="${GPU:-0}"; DRY="${DRY:-0}"; INFER="${INFER:-1}"; STOP_AT="${STOP_AT:-}"
SCRIPTS="${SCRIPTS:-scripts_last_version}"
LOGS="${LOGS:-$HOME/logs_cola_gpu0}"; mkdir -p "$LOGS"
LOCKDIR="${LOCKDIR:-$HOME/logs_multisplit}"; mkdir -p "$LOCKDIR"; LOCKFILE="$LOCKDIR/.lock_gpu${GPU}"
export PYTHONPATH="$HOME/np1264${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU"
STOP_EPOCH=""
[[ -n "$STOP_AT" ]] && { STOP_EPOCH=$(date -d "$STOP_AT" +%s) || { echo "STOP_AT invalido: $STOP_AT"; exit 1; }; }
fits() { [[ -z "$STOP_EPOCH" ]] && return 0; (( $(date +%s) + $1 * 60 <= STOP_EPOCH )); }

# --- comandos de entrenamiento: COPIA de run_kfold.sh / run_multisplit_gpu1.sh; solo --seed pasa a ser el 3er argumento ---
pointnet_cmd() { python -u "$SCRIPTS/pointnet_classic_final_v8_patch.py" --data_dir "$1" --out_dir "$2" \
  --epochs 120 --batch_size 16 --lr 0.0003 --weight_decay 0.0001 --dropout 0.5 --num_workers 4 --device cuda --use_amp \
  --grad_clip 1.0 --d21_internal 8 --bg_index 0 --bg_weight 0.03 --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both \
  --neighbor_every 1 --seed "${3:-42}"; }
transformer_cmd() { python -u "$SCRIPTS/pointnettransformer_classic_final_v5_patch.py" --data_dir "$1" --out_dir "$2" \
  --epochs 120 --batch_size 4 --lr 0.0002 --weight_decay 0.0001 --num_workers 4 --device cuda --seed "${3:-42}" \
  --use_amp --grad_clip 1.0 --bg_index 0 --bg_weight 0.03 --d21_internal 8 \
  --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both --neighbor_every 1 \
  --d_model 256 --embed_hidden 128 --depth 4 --nhead 8 --dim_feedforward 512 --dropout 0.05 \
  --head_hidden 256 --head_dropout 0.05 --use_pos_mlp --pos_hidden 128 --norm_first --activation gelu \
  --token_subsample 2048 --prop_k 3 --prop_chunk 2048; }
pointnetpp_cmd() { python -u "$SCRIPTS/pointnetpp_classic_final_v1_patch.py" --data_dir "$1" --out_dir "$2" \
  --epochs 120 --batch_size 8 --lr 0.0003 --weight_decay 0.0001 --dropout 0.5 --num_workers 4 \
  --infer_num_workers 0 --device cuda --grad_clip 1.0 --d21_internal 8 --bg_index 0 --bg_weight 0.03 \
  --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both --neighbor_every 1 --seed "${3:-42}" \
  --sa1_npoint 1024 --sa1_radius 0.1 --sa1_nsample 32 --sa2_npoint 256 --sa2_radius 0.2 --sa2_nsample 32 \
  --sa3_npoint 64 --sa3_radius 0.4 --sa3_nsample 32; }
dgcnn_cmd() { python -u "$SCRIPTS/train_dgcnn_classic_only_fixed_v9_patch.py" --data_dir "$1" --out_dir "$2" \
  --epochs 120 --batch_size 8 --lr 0.0002 --weight_decay 0.0001 --dropout 0.5 --num_workers 6 \
  --infer_num_workers 0 --device cuda --grad_clip 1.0 --k 20 --emb_dims 768 --knn_chunk_size 1024 \
  --bg_class 0 --bg_weight 0.03 --d21_internal 8 --neighbor_teeth d11:1,d22:9 \
  --neighbor_eval_split both --neighbor_every 1 --seed "${3:-42}" --normalize; }

# modelo -> carpeta de salida | prefijo | nombre en el script de inferencia | funcion
model_info() { case "$1" in
  pointnet)    echo "outputs/pointnet_classic exp03 pointnet pointnet_cmd";;
  transformer) echo "outputs/pointnettransformer exp13 pntransformer transformer_cmd";;
  pointnetpp)  echo "outputs/pointnetpp exp04 pointnetpp pointnetpp_cmd";;
  dgcnn)       echo "outputs/dgcnn exp05 dgcnn dgcnn_cmd";;
  *) return 1;; esac; }

# minutos estimados por modelo y tipo de dataset (propuesta: medidos en corridas previas o escalados; x0.9 si es natural)
est_min() { # modelo clase bg
  local v
  case "$2:$1" in
    aug8:pointnet) v=25;;      aug8:transformer) v=70;;      aug8:pointnetpp) v=365;;     aug8:dgcnn) v=390;;
    noaug8:pointnet) v=10;;    noaug8:transformer) v=25;;    noaug8:pointnetpp) v=106;;   noaug8:dgcnn) v=166;;
    fpsaug8:pointnet) v=20;;   fpsaug8:transformer) v=56;;   fpsaug8:pointnetpp) v=415;;  fpsaug8:dgcnn) v=545;;
    fpsnoaug8:pointnet) v=13;; fpsnoaug8:transformer) v=35;; fpsnoaug8:pointnetpp) v=120;; fpsnoaug8:dgcnn) v=235;;
    aug12:pointnet) v=28;;     aug12:transformer) v=62;;     aug12:pointnetpp) v=470;;    aug12:dgcnn) v=1180;;
    noaug12:pointnet) v=12;;   noaug12:transformer) v=30;;   noaug12:pointnetpp) v=160;;  noaug12:dgcnn) v=400;;
    fpsaug12:pointnet) v=35;;  fpsaug12:transformer) v=80;;
    fpsnoaug12:pointnet) v=15;; fpsnoaug12:transformer) v=40;;
    *) v=600;; esac
  [[ "$3" == nat ]] && v=$(( v * 9 / 10 ))
  echo "$v"
}

complete() { [[ -f "$1/X_train.npz" && -f "$1/X_val.npz" && -f "$1/X_test.npz" && -f "$1/Y_train.npz" && -f "$1/Y_val.npz" && -f "$1/Y_test.npz" ]]; }

# nombre del dataset: el canonico de build_datasets_matriz_CORREGIDO.sh y, si no esta completo, los nombres antiguos equivalentes
resolve() { # N metodo bg aug S
  local N="$1" me="$2" bg="$3" au="$4" S="$5" nat="" root="data/Teeth_3ds/fixed_split/$1"; local -a c=()
  [[ "$bg" == nat ]] && nat="_NATURAL"
  if   [[ "$me" == random && "$au" == aug ]]; then c+=("random_upper_only_splitseed${S}_subseed42_aug2_ALIGNED${nat}"); [[ "$S" == 42 ]] && c+=("random_upper_only_seed42_aug2_ALIGNED${nat}")
  elif [[ "$me" == random ]];                  then c+=("random_upper_only_splitseed${S}_subseed42_noaug${nat}")
  elif [[ "$au" == aug ]];                     then c+=("fps_upper_only_splitseed${S}_subseed42_aug2${nat}")
  else                                              c+=("fps_upper_only_splitseed${S}_subseed42_noaug${nat}"); fi
  if [[ "$N" == 8192 ]]; then
    [[ "$me" == random && "$au" == noaug && "$bg" == cap08 && "$S" == 42 ]] && c+=("random_upper_only_seed42_noaug")
    [[ "$me" == random && "$au" == noaug && "$bg" == nat   && "$S" == 42 ]] && c+=("random_upper_only_seed42_NATURAL_noaug")
    [[ "$me" == fps && "$au" == aug && "$bg" == cap08 ]] && { c+=("fps_multiseed_splitseed${S}_subseed42_aug2_v1"); [[ "$S" == 42 ]] && c+=("fps_upper_only_seed42_aug2"); }
    [[ "$me" == fps && "$au" == noaug && "$bg" == cap08 && "$S" == 42 ]] && c+=("fps_upper_only_seed42_noaug_safe_resume")
  fi
  local x; for x in "${c[@]}"; do complete "$root/$x" && { echo "$root/$x"; return; }; done
  echo "$root/${c[0]}"
}

ITEMS=()
# train|id|modelo|dataset|salida|min|semilla|clase    infer|id|modelo_infer|dataset|carpeta_corrida|min|destino|    kfold|id|modelo|||min||
add_train() { # id modelo N metodo bg aug S semilla clase [subcarpeta] [nombre]
  local id="$1" m="$2" N="$3" me="$4" bg="$5" au="$6" S="$7" seed="$8" cl="$9" sub="${10:-matriz_v2}" nm="${11:-}"
  local fam exp imn fn; read -r fam exp imn fn <<<"$(model_info "$m")"
  local data; data=$(resolve "$N" "$me" "$bg" "$au" "$S")
  [[ -z "$nm" ]] && { nm="${exp}_$(basename "$data")_trainseed${seed}"; [[ "$N" == 12000 ]] && nm="${exp}_$(basename "$data")_N12000_trainseed${seed}"; }
  ITEMS+=("train|$id|$m|$data|$fam/$sub/$nm|$(est_min "$m" "$cl" "$bg")|$seed|$cl")
}
add_infer_fps() { # modelo S
  local m="$1" S="$2" base imn
  case "$m" in
    dgcnn)       base="outputs/dgcnn/dgcnn_real_splits_FPS_v1/exp06_best_config"; imn=dgcnn;;
    pointnetpp)  base="outputs/pointnetpp/pointnetpp_real_splits_FPS_v2/exp04_best_config"; imn=pointnetpp;;
    pointnet)    base="outputs/pointnet_classic/pointnet_real_splits_FPS_v1/exp03_best_config"; imn=pointnet;;
    transformer) base="outputs/pointnettransformer/pointnettransformer_real_splits_FPS_v1/exp13_best_config"; imn=pntransformer;;
  esac
  ITEMS+=("infer|infer_fps_${m}_s${S}|$imn|data/Teeth_3ds/fixed_split/8192/fps_multiseed_splitseed${S}_subseed42_aug2_v1|$base/splitseed${S}_trainseed42|3|outputs/inference_sin_cap/fps5/${m}_splitseed${S}_trainseed42")
}
add_kfold() { ITEMS+=("kfold|kfold_$1|$1|||$2||"); }

build_items() {
  ITEMS=(); local m S bg ts
  # 1) estricta/estandar de la Tabla 6.7 (FPS con cap 0.8): lee X_test tal cual
  for m in dgcnn pointnetpp pointnet transformer; do for S in 1 7 21 42 100; do add_infer_fps "$m" "$S"; done; done
  # 2) semillas de entrenamiento extra de DGCNN y PN++ (particion 1, aleatorio alineado con cap): mide el ruido de entrenamiento
  for ts in 43 44; do for m in pointnetpp dgcnn; do
    local exp; read -r _ exp _ _ <<<"$(model_info "$m")"
    add_train "seed_${m}_s1_ts${ts}" "$m" 8192 random cap08 aug 1 "$ts" aug8 seed_replicas "${exp}_cap08_aug2_aligned_splitseed1_trainseed${ts}"
  done; done
  # 3) k-fold por paciente de PN++
  add_kfold pointnetpp 1560
  # 4) sin aumentacion, aleatorio, 8192 (la particion 42 ya existe)
  for S in 1 7 21 100; do for bg in cap08 nat; do for m in pointnet transformer pointnetpp dgcnn; do
    add_train "noaug8_random_${bg}_${m}_s${S}" "$m" 8192 random "$bg" noaug "$S" 42 noaug8; done; done; done
  # 5) k-fold por paciente de DGCNN
  add_kfold dgcnn 1850
  # 6) 12000 puntos, aleatorio alineado, cap y natural (la particion 42 ya existe para PointNet y PN-T)
  for S in 1 7 21 100; do for bg in cap08 nat; do for m in pointnet transformer; do
    add_train "aug12_random_${bg}_${m}_s${S}" "$m" 12000 random "$bg" aug "$S" 42 aug12; done; done; done
  # 7) FPS 8192 con cap y sin aumentacion (4 modelos)
  for S in 1 7 21 42 100; do for m in pointnet transformer pointnetpp dgcnn; do
    add_train "fps8_cap08_noaug_${m}_s${S}" "$m" 8192 fps cap08 noaug "$S" 42 fpsnoaug8; done; done
  # 8) FPS 8192 natural sin aumentacion (sin DGCNN)
  for S in 1 7 21 42 100; do for m in pointnet transformer pointnetpp; do
    add_train "fps8_nat_noaug_${m}_s${S}" "$m" 8192 fps nat noaug "$S" 42 fpsnoaug8; done; done
  # 9) FPS 8192 natural con aumentacion (sin DGCNN)
  for S in 1 7 21 42 100; do for m in pointnet transformer pointnetpp; do
    add_train "fps8_nat_aug_${m}_s${S}" "$m" 8192 fps nat aug "$S" 42 fpsaug8; done; done
  # 10) 12000 puntos con PointNet y PN-T: el resto de las combinaciones
  for S in 1 7 21 42 100; do for m in pointnet transformer; do
    for bg in cap08 nat; do
      add_train "noaug12_random_${bg}_${m}_s${S}" "$m" 12000 random "$bg" noaug "$S" 42 noaug12
      add_train "fpsaug12_${bg}_${m}_s${S}" "$m" 12000 fps "$bg" aug "$S" 42 fpsaug12
      add_train "fpsnoaug12_${bg}_${m}_s${S}" "$m" 12000 fps "$bg" noaug "$S" 42 fpsnoaug12
    done; done; done
  # 11) extras si sobra tiempo
  for S in 1 7 21 42 100; do add_train "fps8_nat_noaug_dgcnn_s${S}" dgcnn 8192 fps nat noaug "$S" 42 fpsnoaug8; done
}

kfold_done() { # modelo -> 0 si los 5 folds tienen test_metrics_filtered.json
  local fam exp imn fn f; read -r fam exp imn fn <<<"$(model_info "$1")"
  for f in 0 1 2 3 4; do [[ -f "$fam/kfold5/${exp}_cap08_aug2_aligned_kfold5seed42_f${f}/test_metrics_filtered.json" ]] || return 1; done
}
item_status() { # kind id modelo data out
  local kind="$1" id="$2" m="$3" data="$4" out="$5"
  case "$kind" in
    train)
      [[ -f "$out/test_metrics_filtered.json" ]] && { echo HECHO; return; }
      complete "$data" || { echo SIN_DATASET; return; }
      pgrep -f -- "augmentation_and_split.*--out_dir ${data}( |\$)" >/dev/null 2>&1 && { echo EN_CONSTRUCCION; return; }
      [[ -d "$out" && -n "$(ls -A "$out" 2>/dev/null)" ]] && { echo INCOMPLETO_PREVIO; return; }
      echo FALTA;;
    infer)
      [[ -f "$7/summary.json" ]] && { echo HECHO; return; }
      [[ -f "$out/best.pt" ]] || { echo SIN_CHECKPOINT; return; }
      [[ -f "$data/X_test.npz" && -f "$data/Y_test.npz" ]] || { echo SIN_DATASET; return; }
      echo FALTA;;
    kfold) kfold_done "$m" && echo HECHO || echo FALTA;;
  esac
}

gpu_wait() { local i used
  for i in $(seq 1 30); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | head -1 | tr -d ' ')
    [[ -z "$used" || ! "$used" =~ ^[0-9]+$ || "$used" -le 1500 ]] && return 0
    echo "[$(date '+%H:%M')] la GPU $GPU usa ${used} MiB; espero 1 min ($i/30)"; sleep 60
  done; return 1; }
run_infer() { # modelo_infer ckptdir data destino logfile N
  [[ -f "$4/summary.json" ]] && return 0
  python -u "$SCRIPTS/infer_test_sin_control_fondo.py" --model "$1" --ckpt "$2/best.pt" --capped_dir "$3" --split test \
    --N "${6:-8192}" --out_dir "$4" --device cuda --teeth "d11:1,d21:8,d22:9" 2>&1 | tee -a "$5"; }

declare -A TRIED=()
declare -A FINAL=()
BAD=()
run_item() { # devuelve 0 si lo intento
  local kind="$1" id="$2" m="$3" data="$4" out="$5" est="$6" a7="$7" a8="${8:-}"
  local fam exp imn fn; read -r fam exp imn fn <<<"$(model_info "$m" 2>/dev/null || true)"
  TRIED[$id]=1
  case "$kind" in
    train)
      echo "=== [$id] $(date '+%F %H:%M') est ~${est} min -> $out"
      ( flock 9
        gpu_wait || { echo "[$id] la GPU sigue ocupada: no lanzo"; exit 3; }
        mkdir -p "$out"; "$fn" "$data" "$out" "$a7" 2>&1 | tee "$LOGS/${id}_train.log" ) 9>"$LOCKFILE"
      if [[ -f "$out/test_metrics_filtered.json" ]]; then
        FINAL[$id]="OK"
        if [[ "$INFER" == 1 ]]; then n=8192; [[ "$data" == */12000/* ]] && n=12000
          ( flock 9; run_infer "$imn" "$out" "$data" "outputs/inference_sin_cap/matriz_v2/$(basename "$out")" "$LOGS/${id}_infer.log" "$n" || echo "[infer] FALLO $id" ) 9>"$LOCKFILE"; fi
      else FINAL[$id]="FALLO/INCOMPLETO -> $LOGS/${id}_train.log"; BAD+=("$id"); fi;;
    infer)
      echo "=== [$id] $(date '+%F %H:%M') inferencia -> $a7"
      ( flock 9; gpu_wait || exit 3; run_infer "$m" "$out" "$data" "$a7" "$LOGS/${id}.log" ) 9>"$LOCKFILE"
      [[ -f "$a7/summary.json" ]] && FINAL[$id]="OK" || { FINAL[$id]="FALLO -> $LOGS/${id}.log"; BAD+=("$id"); };;
    kfold)
      echo "=== [$id] $(date '+%F %H:%M') k-fold de $m (run_kfold.sh; maneja su propio cerrojo)"
      MODE=train GPU="$GPU" MODELS="$m" STOP_AT="$STOP_AT" INFER="$INFER" bash "$SCRIPTS/run_kfold.sh" 2>&1 | tee -a "$LOGS/${id}.log"
      kfold_done "$m" && FINAL[$id]="OK" || { FINAL[$id]="INCOMPLETO (revisa $LOGS/${id}.log)"; BAD+=("$id"); };;
  esac
}

fmt_dt() { date -d "@$1" '+%d-%b %H:%M'; }
if [[ "$DRY" == 1 ]]; then
  build_items; cum=0; t0=$(date +%s); nfalta=0
  echo "PLAN (propuesta): ahora $(date '+%F %H:%M') | STOP_AT=${STOP_AT:-sin limite} | horas acumuladas en serie, sin pausas"
  printf '%-18s %-44s %7s %8s  %s\n' ESTADO ID MIN ACUM_H TERMINA
  for it in "${ITEMS[@]}"; do
    IFS='|' read -r kind id m data out est a7 a8 <<<"$it"
    [[ -n "${SKIP_RE:-}" && "$id" =~ $SKIP_RE ]] && continue
    st=$(item_status "$kind" "$id" "$m" "$data" "$out" "$est" "$a7")
    case "$st" in HECHO) printf '%-18s %-44s\n' "$st" "$id"; continue;; esac
    if [[ "$st" == FALTA || "$st" == SIN_DATASET || "$st" == EN_CONSTRUCCION ]]; then
      cum=$(( cum + est )); eta=$(( t0 + cum * 60 )); tag=""
      [[ -n "$STOP_EPOCH" && $eta -gt $STOP_EPOCH ]] && tag="  <- NO ALCANZA ANTES DE STOP_AT"
      printf '%-18s %-44s %7s %8s  %s%s\n' "$st" "$id" "$est" "$(awk -v m=$cum 'BEGIN{printf "%.1f", m/60}')" "$(fmt_dt $eta)" "$tag"
    else printf '%-18s %-44s\n' "$st" "$id"; fi
  done
  echo "Total por hacer: $(awk -v m=$cum 'BEGIN{printf "%.1f", m/60}') h  (termina $(fmt_dt $(( t0 + cum * 60 ))) si todo corre sin pausas)"
  exit 0
fi

exec 8>"$LOCKDIR/.lock_cola_maestra_gpu${GPU}"
flock -n 8 || { echo "Ya hay una cola maestra corriendo para la GPU $GPU. No lanzo otra."; exit 1; }
echo "COLA MAESTRA GPU=$GPU STOP_AT=${STOP_AT:-sin limite} INFER=$INFER inicio $(date '+%F %H:%M')"
while true; do
  build_items; ran=0; pending=0
  for it in "${ITEMS[@]}"; do
    IFS='|' read -r kind id m data out est a7 a8 <<<"$it"
    [[ -n "${SKIP_RE:-}" && "$id" =~ $SKIP_RE ]] && continue
    [[ -n "${TRIED[$id]:-}" ]] && continue
    st=$(item_status "$kind" "$id" "$m" "$data" "$out" "$est" "$a7")
    case "$st" in
      HECHO|SIN_CHECKPOINT) continue;;
      SIN_DATASET|EN_CONSTRUCCION) pending=1; continue;;
      INCOMPLETO_PREVIO) [[ -z "${FINAL[$id]:-}" ]] && { FINAL[$id]="INCOMPLETO_PREVIO (omitido; apartar con mv y relanzar)"; echo "[$id] INCOMPLETO_PREVIO en $out: no lo toco"; }; continue;;
    esac
    fits "$est" || { [[ -z "${FINAL[$id]:-}" ]] && FINAL[$id]="OMITIDO (no termina antes de STOP_AT)"; continue; }
    run_item "$kind" "$id" "$m" "$data" "$out" "$est" "$a7" "$a8"; ran=1; break
  done
  [[ $ran == 1 ]] && continue
  if [[ $pending == 1 ]] && pgrep -f "augmentation_and_split" >/dev/null 2>&1 && { [[ -z "$STOP_EPOCH" ]] || (( $(date +%s) < STOP_EPOCH )); }; then
    echo "[$(date '+%F %H:%M')] nada listo para entrenar; hay datasets en construccion: espero 5 min"; sleep 300; continue
  fi
  break
done
echo; echo "================ RESUMEN $(date '+%F %H:%M') ================"
for k in "${!FINAL[@]}"; do echo "$k ${FINAL[$k]}"; done | sort
echo "Con problemas: ${#BAD[@]}"; for b in "${BAD[@]}"; do echo "  $b"; done
