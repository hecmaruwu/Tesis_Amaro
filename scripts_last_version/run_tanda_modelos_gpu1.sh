#!/usr/bin/env bash
# =============================================================================
# run_tanda_modelos_gpu1.sh - Transformer, PN++ y DGCNN en las configuraciones nuevas (1 semilla)
#
# Desde ~/Tesis_Amaro, en tmux:
#   STOP_AT="2026-11-29 08:00" bash scripts_last_version/run_tanda_modelos_gpu1.sh 2>&1 | tee ~/log_tanda_modelos.log
#
# Jobs (por prioridad: lo barato y mas informativo primero). EST = horas estimadas, NO medidas
# (extrapoladas de corridas anteriores; el aug triplica los datos de train):
#   T1  Transformer  8192  natural + aug alineado        ~1 h
#   P1  PN++         8192  natural, sin aug              ~1.7 h   (medido: 6049 s en cap 0.8)
#   D1  DGCNN        8192  natural, sin aug              ~3.2 h   (medido: 11658 s en cap 0.8)
#   T2  Transformer  12000 cap 0.8 + aug alineado        ~1.5 h
#   T3  Transformer  12000 natural + aug alineado        ~1.5 h
#   P2  PN++         8192  cap 0.8 + aug alineado        ~5 h
#   P3  PN++         8192  natural + aug alineado        ~5 h
#   D2  DGCNN        8192  cap 0.8 + aug alineado        ~10 h
#   D3  DGCNN        8192  natural + aug alineado        ~10 h
#
# Variables:
#   GPU=1   STOP_AT="AAAA-MM-DD HH:MM" (cualquier fecha que entienda `date -d`; no lanza un job
#           que no alcance a terminar antes)   ONLY="T1 P1"   SKIP="D3"   DRY=1   INFER=0
# Para usar la GPU a dos manos (si nvidia-smi muestra memoria de sobra), abre dos tmux:
#   ONLY="T1 T2 T3 D1 D2 D3" ...    y en el otro    ONLY="P1 P2 P3" ...
# Un job con test_metrics_filtered.json se salta. Un fallo no detiene la tanda.
# =============================================================================
set -u
GPU="${GPU:-1}"; STOP_AT="${STOP_AT:-}"; ONLY="${ONLY:-}"; SKIP="${SKIP:-}"
DRY="${DRY:-0}"; INFER="${INFER:-1}"
SCRIPTS="${SCRIPTS:-scripts_last_version}"
LOGS="${LOGS:-$HOME/logs_tanda_modelos}"; mkdir -p "$LOGS"
export PYTHONPATH="$HOME/np1264${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU"

STOP_EPOCH=""
[[ -n "$STOP_AT" ]] && { STOP_EPOCH=$(date -d "$STOP_AT" +%s) || { echo "STOP_AT invalido: $STOP_AT"; exit 1; }; }
fits() { [[ -z "$STOP_EPOCH" ]] && return 0; (( $(date +%s) + $1 * 60 <= STOP_EPOCH )); }
in_list() { local x="$1"; shift; for y in $*; do [[ "$x" == "$y" ]] && return 0; done; return 1; }

D8="data/Teeth_3ds/fixed_split/8192"; D12="data/Teeth_3ds/fixed_split/12000"
CAP8="$D8/random_upper_only_seed42_aug2_ALIGNED"
NAT8="$D8/random_upper_only_seed42_aug2_ALIGNED_NATURAL"
NAT8_NOAUG="$D8/random_upper_only_seed42_NATURAL_noaug"
CAP12="$D12/random_upper_only_seed42_aug2_ALIGNED"
NAT12="$D12/random_upper_only_seed42_aug2_ALIGNED_NATURAL"
RESULTS=()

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

infer() { # $1=modelo $2=out $3=data $4=N
  [[ "$INFER" == 1 ]] || return 0
  [[ -f "$2/best.pt" ]] || { echo "[infer] sin best.pt en $2"; return 0; }
  local dest="outputs/inference_sin_cap/tanda_modelos/$(basename "$2")"
  [[ -f "$dest/summary.md" ]] && return 0
  python -u "$SCRIPTS/infer_test_sin_control_fondo.py" --model "$1" --ckpt "$2/best.pt" \
    --capped_dir "$3" --split test --N "$4" --out_dir "$dest" --device cuda \
    --teeth "d11:1,d21:8,d22:9" || echo "[infer] FALLO $2"
}

# job ID EST_HORAS MODELO_INFER FUNC DATA OUT N
job() {
  local id="$1" est_h="$2" minf="$3" fn="$4" data="$5" out="$6" n="$7"
  local est_min=$(( est_h * 60 ))
  [[ -n "$ONLY" ]] && ! in_list "$id" "$ONLY" && return 0
  [[ -n "$SKIP" ]] && in_list "$id" "$SKIP" && { RESULTS+=("$id SALTADO"); return 0; }
  if [[ ! -f "$data/X_train.npz" ]]; then echo "[$id] falta $data"; RESULTS+=("$id OMITIDO (sin dataset)"); return 0; fi
  if [[ -f "$out/test_metrics_filtered.json" ]]; then
    echo "[$id] ya entrenado -> solo inferencia"; [[ "$DRY" == 1 ]] || infer "$minf" "$out" "$data" "$n"
    RESULTS+=("$id YA ESTABA HECHO"); return 0
  fi
  if ! fits "$est_min"; then echo "[$id] no alcanza el tiempo (est ${est_h} h, STOP_AT=$STOP_AT)"; RESULTS+=("$id OMITIDO (sin tiempo)"); return 0; fi
  echo "=== [$id] $(date '+%F %H:%M')  est ~${est_h} h -> $out"
  [[ "$DRY" == 1 ]] && { RESULTS+=("$id (dry-run)"); return 0; }
  local t0=$(date +%s); mkdir -p "$out"
  "$fn" "$data" "$out" 2>&1 | tee "$LOGS/${id}_train.log"
  local mins=$(( ($(date +%s) - t0) / 60 ))
  if [[ -f "$out/test_metrics_filtered.json" ]]; then
    infer "$minf" "$out" "$data" "$n" 2>&1 | tee "$LOGS/${id}_infer.log"; RESULTS+=("$id OK (${mins} min)")
  else RESULTS+=("$id FALLO/INCOMPLETO (${mins} min) -> $LOGS/${id}_train.log"); fi
}

echo "GPU=$GPU STOP_AT=${STOP_AT:-sin limite} inicio $(date '+%F %H:%M')"
job T1 1  pntransformer transformer_cmd "$NAT8"       outputs/pointnettransformer/aug_aligned_check/exp13_natural_aug2_aligned 8192
job P1 2  pointnetpp    pointnetpp_cmd  "$NAT8_NOAUG" outputs/pointnetpp/natural_check/exp04_natural_noaug 8192
job D1 4  dgcnn         dgcnn_cmd       "$NAT8_NOAUG" outputs/dgcnn/natural_check/exp05_natural_noaug 8192
job T2 2  pntransformer transformer_cmd "$CAP12"      outputs/pointnettransformer/aug_aligned_check/exp13_cap08_aug2_aligned_12000 12000
job T3 2  pntransformer transformer_cmd "$NAT12"      outputs/pointnettransformer/aug_aligned_check/exp13_natural_aug2_aligned_12000 12000
job P2 5  pointnetpp    pointnetpp_cmd  "$CAP8"       outputs/pointnetpp/aug_aligned_check/exp04_cap08_aug2_aligned 8192
job P3 5  pointnetpp    pointnetpp_cmd  "$NAT8"       outputs/pointnetpp/aug_aligned_check/exp04_natural_aug2_aligned 8192
job D2 10 dgcnn         dgcnn_cmd       "$CAP8"       outputs/dgcnn/aug_aligned_check/exp05_cap08_aug2_aligned 8192
job D3 10 dgcnn         dgcnn_cmd       "$NAT8"       outputs/dgcnn/aug_aligned_check/exp05_natural_aug2_aligned 8192

echo; echo "================ RESUMEN $(date '+%F %H:%M') ================"
printf '%s\n' "${RESULTS[@]}"
echo "Logs: $LOGS ; inferencias: outputs/inference_sin_cap/tanda_modelos/"
