#!/usr/bin/env bash
# =============================================================================
# run_multisplit_gpu1.sh - multi-split (semillas de PARTICION 1, 7, 21, 100) con aumentacion ALINEADA
#
# Mismos comandos de entrenamiento que run_tanda_modelos_gpu1.sh / run_pointnet_tanda_gpu1.sh (semilla de
# entrenamiento siempre 42; cambia la particion). Salidas en carpetas NUEVAS (*/aug_aligned_multisplit/...).
#
# Desde ~/Tesis_Amaro:
#   1) VER el plan sin ejecutar nada:   DRY=1 bash scripts_last_version/run_multisplit_gpu1.sh
#   2) Lanzar (GPU 1, fuera de la CPU 13, en segundo plano):
#      CPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,14,15
#      nohup taskset -c $CPUS bash scripts_last_version/run_multisplit_gpu1.sh > ~/logs_multisplit_master.log 2>&1 &
#
# Variables:  GPU=1  MODELS="pointnet transformer"  (opciones: pointnet transformer pointnetpp dgcnn)
#             SPLITS="1 7 21 100"  BGS="cap08 nat"  STOP_AT="2026-11-30 08:00"  INFER=0  DRY=1
# SEGURIDAD: no borra ni mueve nada; solo crea carpetas nuevas. Salta lo que tiene test_metrics_filtered.json,
# lo que su dataset no esta completo o sigue en construccion, y NO toca una carpeta de salida que ya tenga
# archivos pero no este terminada (la marca INCOMPLETO_PREVIO). Un cerrojo impide dos colas en la misma GPU.
# =============================================================================
set -u
GPU="${GPU:-1}"; MODELS="${MODELS:-pointnet transformer}"; SPLITS="${SPLITS:-1 7 21 100}"; BGS="${BGS:-cap08 nat}"
STOP_AT="${STOP_AT:-}"; DRY="${DRY:-0}"; INFER="${INFER:-1}"
SCRIPTS="${SCRIPTS:-scripts_last_version}"
LOGS="${LOGS:-$HOME/logs_multisplit}"; mkdir -p "$LOGS"
export PYTHONPATH="$HOME/np1264${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU"
D8="data/Teeth_3ds/fixed_split/8192"; N=8192

if [[ "$DRY" != 1 ]]; then
  exec 9>"$LOGS/.lock_gpu${GPU}"
  flock -n 9 || { echo "Ya hay una cola corriendo en la GPU $GPU (cerrojo $LOGS/.lock_gpu${GPU}). No lanzo otra."; exit 1; }
fi
STOP_EPOCH=""
[[ -n "$STOP_AT" ]] && { STOP_EPOCH=$(date -d "$STOP_AT" +%s) || { echo "STOP_AT invalido: $STOP_AT"; exit 1; }; }
fits() { [[ -z "$STOP_EPOCH" ]] && return 0; (( $(date +%s) + $1 * 60 <= STOP_EPOCH )); }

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

# modelo -> carpeta de salida | prefijo | nombre en el script de inferencia | funcion | minutos estimados (medidos en tus corridas)
model_info() { case "$1" in
  pointnet)    echo "outputs/pointnet_classic exp03 pointnet pointnet_cmd 30";;
  transformer) echo "outputs/pointnettransformer exp13 pntransformer transformer_cmd 70";;
  pointnetpp)  echo "outputs/pointnetpp exp04 pointnetpp pointnetpp_cmd 700";;
  dgcnn)       echo "outputs/dgcnn exp05 dgcnn dgcnn_cmd 420";;
  *) return 1;; esac; }

status() { # $1=data $2=out
  [[ -f "$2/test_metrics_filtered.json" ]] && { echo HECHO; return; }
  for f in X_train X_val X_test Y_train Y_val Y_test; do [[ -f "$1/$f.npz" ]] || { echo SIN_DATASET; return; }; done
  pgrep -f -- "augmentation_and_split.*--out_dir ${1}( |\$)" >/dev/null 2>&1 && { echo EN_CONSTRUCCION; return; }
  [[ -d "$2" && -n "$(ls -A "$2" 2>/dev/null)" ]] && { echo INCOMPLETO_PREVIO; return; }
  echo FALTA
}
infer() { # $1=modelo $2=out $3=data
  [[ "$INFER" == 1 ]] || return 0
  [[ -f "$2/best.pt" ]] || { echo "[infer] sin best.pt en $2"; return 0; }
  local dest="outputs/inference_sin_cap/aug_aligned_multisplit/$(basename "$2")"
  [[ -f "$dest/summary.md" ]] && return 0
  python -u "$SCRIPTS/infer_test_sin_control_fondo.py" --model "$1" --ckpt "$2/best.pt" --capped_dir "$3" --split test \
    --N "$N" --out_dir "$dest" --device cuda --teeth "d11:1,d21:8,d22:9" || echo "[infer] FALLO $2"
}

RESULTS=()
echo "GPU=$GPU MODELS='$MODELS' SPLITS='$SPLITS' BGS='$BGS' STOP_AT=${STOP_AT:-sin limite} DRY=$DRY inicio $(date '+%F %H:%M')"
for m in $MODELS; do
  info=$(model_info "$m") || { echo "modelo desconocido: $m"; continue; }
  read -r fam pre minf fn est <<<"$info"
  for bg in $BGS; do
    case "$bg" in cap08) suf="aug2_ALIGNED"; tag="cap08";; nat) suf="aug2_ALIGNED_NATURAL"; tag="natural";; *) echo "bg desconocido: $bg"; continue;; esac
    for s in $SPLITS; do
      data="$D8/random_upper_only_splitseed${s}_subseed42_${suf}"
      out="$fam/aug_aligned_multisplit/${pre}_${tag}_aug2_aligned_splitseed${s}"
      id="${m}_${tag}_s${s}"
      st=$(status "$data" "$out")
      printf '%-18s %-16s %s\n' "$st" "$id" "$out"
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
echo "Logs: $LOGS ; inferencias: outputs/inference_sin_cap/aug_aligned_multisplit/"
