#!/usr/bin/env bash
# =============================================================================
# run_tanda_gpu1.sh  -  tanda de experimentos secuenciales en UNA gpu
#
# USO (desde tmux, en la carpeta donde corres siempre: la que contiene data/ y outputs/):
#   STOP_AT=17:30 bash scripts_last_version/run_tanda_gpu1.sh 2>&1 | tee ~/logs_tanda_master.log
#
# Variables opcionales:
#   GPU=1             gpu a usar (default 1)
#   STOP_AT=HH:MM     hora limite HOY: no lanza un job si (ahora + estimado) > STOP_AT
#   ONLY="J1 J3"      correr solo esos jobs (ver lista abajo)
#   SKIP="J6 J7"      saltar esos jobs
#   DRY=1             solo muestra que correria (no ejecuta nada)
#
# Cada job: si ya existe su test_metrics_filtered.json se SALTA (se puede relanzar sin miedo).
# Un job que falla NO detiene la tanda; se anota en el resumen final.
# =============================================================================
set -u
GPU="${GPU:-1}"
STOP_AT="${STOP_AT:-}"
ONLY="${ONLY:-}"
SKIP="${SKIP:-}"
DRY="${DRY:-0}"

SCRIPTS="${SCRIPTS:-scripts_last_version}"
LOGS="${LOGS:-$HOME/logs_tanda}"
mkdir -p "$LOGS"

export PYTHONPATH="$HOME/np1264${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU"

BASE8="data/Teeth_3ds/fixed_split/8192"
BASE12="data/Teeth_3ds/fixed_split/12000"
MERGED="data/Teeth_3ds/merged_200000_safe_excl_wisdom_upper_only"
DS_ALIGN_CAP="$BASE8/random_upper_only_seed42_aug2_ALIGNED"
DS_ALIGN_NAT="$BASE8/random_upper_only_seed42_aug2_ALIGNED_NATURAL"
DS_ALIGN_CAP12="$BASE12/random_upper_only_seed42_aug2_ALIGNED"
DS_NAT_NOAUG="$BASE8/random_upper_only_seed42_NATURAL_noaug"

RESULTS=()
STOP_EPOCH=""
if [[ -n "$STOP_AT" ]]; then
  STOP_EPOCH=$(date -d "today $STOP_AT" +%s) || { echo "STOP_AT invalido: $STOP_AT"; exit 1; }
fi

in_list() { local x="$1"; shift; for y in $*; do [[ "$x" == "$y" ]] && return 0; done; return 1; }

# ¿alcanza el tiempo? $1 = minutos estimados
fits() {
  [[ -z "$STOP_EPOCH" ]] && return 0
  local need=$(( $(date +%s) + $1 * 60 ))
  (( need <= STOP_EPOCH ))
}

# ---------- argumentos comunes de entrenamiento ----------
pointnet_cmd() { # $1=data $2=out
  python -u "$SCRIPTS/pointnet_classic_final_v8_patch.py" --data_dir "$1" --out_dir "$2" \
    --epochs 120 --batch_size 16 --lr 0.0003 --weight_decay 0.0001 --dropout 0.5 \
    --num_workers 4 --device cuda --use_amp --grad_clip 1.0 --d21_internal 8 --bg_index 0 \
    --bg_weight 0.03 --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both --neighbor_every 1 --seed 42
}
transformer_cmd() { # $1=data $2=out
  python -u "$SCRIPTS/pointnettransformer_classic_final_v5_patch.py" --data_dir "$1" --out_dir "$2" \
    --epochs 120 --batch_size 4 --lr 0.0002 --weight_decay 0.0001 --num_workers 4 --device cuda \
    --seed 42 --use_amp --grad_clip 1.0 --bg_index 0 --bg_weight 0.03 --d21_internal 8 \
    --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both --neighbor_every 1 \
    --d_model 256 --embed_hidden 128 --depth 4 --nhead 8 --dim_feedforward 512 --dropout 0.05 \
    --head_hidden 256 --head_dropout 0.05 --use_pos_mlp --pos_hidden 128 --norm_first \
    --activation gelu --token_subsample 2048 --prop_k 3 --prop_chunk 2048
}
pointnetpp_cmd() { # $1=data $2=out
  python -u "$SCRIPTS/pointnetpp_classic_final_v1_patch.py" --data_dir "$1" --out_dir "$2" \
    --epochs 120 --batch_size 8 --lr 0.0003 --weight_decay 0.0001 --dropout 0.5 \
    --num_workers 4 --infer_num_workers 0 --device cuda --grad_clip 1.0 --d21_internal 8 \
    --bg_index 0 --bg_weight 0.03 --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both \
    --neighbor_every 1 --seed 42 --sa1_npoint 1024 --sa1_radius 0.1 --sa1_nsample 32 \
    --sa2_npoint 256 --sa2_radius 0.2 --sa2_nsample 32 --sa3_npoint 64 --sa3_radius 0.4 --sa3_nsample 32
}
dgcnn_cmd() { # $1=data $2=out
  python -u "$SCRIPTS/train_dgcnn_classic_only_fixed_v9_patch.py" --data_dir "$1" --out_dir "$2" \
    --epochs 120 --batch_size 8 --lr 0.0002 --weight_decay 0.0001 --dropout 0.5 \
    --num_workers 6 --infer_num_workers 0 --device cuda --grad_clip 1.0 --k 20 --emb_dims 768 \
    --knn_chunk_size 1024 --bg_class 0 --bg_weight 0.03 --d21_internal 8 \
    --neighbor_teeth d11:1,d22:9 --neighbor_eval_split both --neighbor_every 1 --seed 42 --normalize
}

# ---------- inferencia estandar + dientes (no detiene la tanda si falla) ----------
infer() { # $1=modelo $2=out_run $3=data $4=N
  local best="$2/best.pt"
  if [[ ! -f "$best" ]]; then echo "[infer] no existe $best (se omite)"; return 0; fi
  local dest="outputs/inference_sin_cap/tanda_gpu1/$(basename "$2")"
  [[ -f "$dest/summary.md" ]] && { echo "[infer] ya existe $dest"; return 0; }
  python -u "$SCRIPTS/infer_test_sin_control_fondo.py" --model "$1" --ckpt "$best" \
    --capped_dir "$3" --split test --N "$4" --out_dir "$dest" --device cuda \
    --teeth "d11:1,d21:8,d22:9" || echo "[infer] FALLO inferencia de $2 (revisar log)"
}

# ---------- ejecutor de job de entrenamiento ----------
# run_job ID EST_MIN MODELO_INFER FUNC DATA OUT N
run_job() {
  local id="$1" est="$2" minf="$3" fn="$4" data="$5" out="$6" n="$7"
  if [[ -n "$ONLY" ]] && ! in_list "$id" "$ONLY"; then return 0; fi
  if [[ -n "$SKIP" ]] && in_list "$id" "$SKIP"; then RESULTS+=("$id SALTADO (SKIP)"); return 0; fi
  if [[ -f "$out/test_metrics_filtered.json" ]]; then
    echo "[$id] ya terminado ($out) -> solo inferencia"
    [[ "$DRY" == 1 ]] || infer "$minf" "$out" "$data" "$n"
    RESULTS+=("$id YA ESTABA HECHO"); return 0
  fi
  if ! fits "$est"; then
    echo "[$id] no alcanza el tiempo (est ${est} min, STOP_AT=$STOP_AT) -> omitido"
    RESULTS+=("$id OMITIDO (sin tiempo)"); return 0
  fi
  if [[ ! -f "$data/X_train.npz" ]]; then
    echo "[$id] falta dataset $data -> omitido"; RESULTS+=("$id OMITIDO (sin dataset)"); return 0
  fi
  echo "=== [$id] $(date '+%H:%M')  est ~${est} min  -> $out"
  if [[ "$DRY" == 1 ]]; then RESULTS+=("$id (dry-run)"); return 0; fi
  local t0=$(date +%s)
  mkdir -p "$out"
  if "$fn" "$data" "$out" 2>&1 | tee "$LOGS/${id}_train.log"; then :; fi
  local mins=$(( ($(date +%s) - t0) / 60 ))
  if [[ -f "$out/test_metrics_filtered.json" ]]; then
    infer "$minf" "$out" "$data" "$n" 2>&1 | tee "$LOGS/${id}_infer.log"
    RESULTS+=("$id OK (${mins} min)")
  else
    RESULTS+=("$id FALLO/INCOMPLETO (${mins} min) -> ver $LOGS/${id}_train.log")
  fi
}

# ---------- construccion de datasets (CPU) ----------
build_ds() { # ID EST DEST N [--cap_bg X]
  local id="$1" est="$2" dest="$3" n="$4"; shift 4
  local parent="${id%b}"   # J3b -> J3 (se filtra con ONLY/SKIP del job padre)
  if [[ -n "$ONLY" ]] && ! in_list "$parent" "$ONLY"; then return 0; fi
  if [[ -n "$SKIP" ]] && in_list "$parent" "$SKIP"; then return 0; fi
  if [[ -f "$dest/X_train.npz" ]]; then echo "[$id] dataset ya existe: $dest"; return 0; fi
  fits "$est" || { echo "[$id] sin tiempo para construir $dest"; RESULTS+=("$id OMITIDO (sin tiempo)"); return 0; }
  echo "=== [$id] construyendo $dest ($(date '+%H:%M'))"
  [[ "$DRY" == 1 ]] && return 0
  python -u "$SCRIPTS/augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py" \
    --dataset_dir "$MERGED" --out_dir "$dest" --N "$n" --sampling_method random "$@" \
    --seed 42 --use_augmentation --augment_times 2 --ensure_coverage --use_safe_resume \
    2>&1 | tee "$LOGS/${id}_build.log"
  [[ -f "$dest/X_train.npz" ]] && RESULTS+=("$id dataset OK") || RESULTS+=("$id dataset FALLO")
}

echo "GPU=$GPU  STOP_AT=${STOP_AT:-sin limite}  inicio $(date '+%F %H:%M')"

# ============================ ORDEN DE PRIORIDAD ============================
# J1  Transformer, aug ALINEADO, cap 0.8, 8192 (el que quedo lanzado anoche)   ~120 min
run_job J1 120 pntransformer transformer_cmd "$DS_ALIGN_CAP" \
        outputs/pointnettransformer/aug_aligned_check/exp13_cap08_aug2_aligned 8192

# J2  PointNet, aug ALINEADO, cap 0.8: solo inferencia estandar si ya esta entrenado
run_job J2 50 pointnet pointnet_cmd "$DS_ALIGN_CAP" \
        outputs/pointnet_classic/aug_aligned_check/exp03_cap08_aug2_aligned 8192

# J3  dataset aug ALINEADO + distribucion NATURAL (CPU)                         ~10 min
build_ds J3b 15 "$DS_ALIGN_NAT" 8192
# J3  PointNet natural + aug alineado                                           ~45 min
run_job J3 45 pointnet pointnet_cmd "$DS_ALIGN_NAT" \
        outputs/pointnet_classic/aug_aligned_check/exp03_natural_aug2_aligned 8192
# J4  Transformer natural + aug alineado                                        ~120 min
run_job J4 120 pntransformer transformer_cmd "$DS_ALIGN_NAT" \
        outputs/pointnettransformer/aug_aligned_check/exp13_natural_aug2_aligned 8192

# J5  dataset 12000 puntos, aug alineado, cap 0.8 (CPU)                         ~15 min
build_ds J5b 20 "$DS_ALIGN_CAP12" 12000 --cap_bg 0.8
# J5  PointNet 12000                                                            ~60 min
run_job J5 60 pointnet pointnet_cmd "$DS_ALIGN_CAP12" \
        outputs/pointnet_classic/aug_aligned_check/exp03_cap08_aug2_aligned_12000 12000
# J6  Transformer 12000                                                         ~150 min
run_job J6 150 pntransformer transformer_cmd "$DS_ALIGN_CAP12" \
        outputs/pointnettransformer/aug_aligned_check/exp13_cap08_aug2_aligned_12000 12000

# J7  PN++ natural sin aug (dataset natural noaug ya existe)                    ~100 min
run_job J7 100 pointnetpp pointnetpp_cmd "$DS_NAT_NOAUG" \
        outputs/pointnetpp/natural_check/exp04_natural_noaug 8192
# J8  DGCNN natural sin aug                                                     ~190 min
run_job J8 190 dgcnn dgcnn_cmd "$DS_NAT_NOAUG" \
        outputs/dgcnn/natural_check/exp05_natural_noaug 8192

echo
echo "================ RESUMEN $(date '+%F %H:%M') ================"
printf '%s\n' "${RESULTS[@]}"
echo "Logs en $LOGS ; inferencias en outputs/inference_sin_cap/tanda_gpu1/"
