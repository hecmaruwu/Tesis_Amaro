#!/usr/bin/env bash
# =============================================================================
# build_datasets_multiseed.sh - arma (solo CPU) los datasets multi-split del pipeline
# RANDOM con augmentation ALINEADO, para las semillas de split 1, 7, 21 y 100
# (la 42 ya existe: es el dataset base de las corridas de hoy).
#
# Correr desde ~/Tesis_Amaro, en OTRA ventana de tmux (no toca la GPU):
#   bash scripts_last_version/build_datasets_multiseed.sh 2>&1 | tee ~/log_build_multiseed.log
#
# Configuraciones (CONFIGS, separadas por espacio):
#   cap08_8192   control de fondo 0.8, 8192 pts      (default)
#   nat_8192     natural (sin cap),    8192 pts      (default)
#   cap08_12000  control de fondo 0.8, 12000 pts     (opcional)
#   nat_12000    natural (sin cap),    12000 pts     (opcional)
#
# Variables:
#   SPLITSEEDS="1 7 21 100"   semillas de split
#   CONFIGS="cap08_8192 nat_8192"
#   DRY=1                     solo muestra que haria
#
# Cada dataset ya existente (X_train.npz) se salta. Un fallo no detiene el resto.
# Salida: data/Teeth_3ds/fixed_split/{8192|12000}/random_upper_only_splitseed{S}_subseed42_aug2_ALIGNED[_NATURAL]
# =============================================================================
set -u
SPLITSEEDS="${SPLITSEEDS:-1 7 21 100}"
CONFIGS="${CONFIGS:-cap08_8192 nat_8192}"
DRY="${DRY:-0}"
SCRIPTS="${SCRIPTS:-scripts_last_version}"
LOGS="${LOGS:-$HOME/logs_build_multiseed}"
mkdir -p "$LOGS"

export PYTHONPATH="$HOME/np1264${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""          # nada de GPU aqui
RESULTS=()

for S in $SPLITSEEDS; do
  SRC="data/Teeth_3ds/merged_200000_safe_excl_wisdom_upper_only_splitseed${S}"
  if [[ ! -d "$SRC" ]]; then
    echo "[split $S] no existe $SRC -> omitido"; RESULTS+=("split$S OMITIDO (sin merged)"); continue
  fi
  for CFG in $CONFIGS; do
    case "$CFG" in
      cap08_8192)  N=8192;  CAP="--cap_bg 0.8"; SUF="ALIGNED" ;;
      nat_8192)    N=8192;  CAP="";             SUF="ALIGNED_NATURAL" ;;
      cap08_12000) N=12000; CAP="--cap_bg 0.8"; SUF="ALIGNED" ;;
      nat_12000)   N=12000; CAP="";             SUF="ALIGNED_NATURAL" ;;
      *) echo "config desconocida: $CFG"; continue ;;
    esac
    OUT="data/Teeth_3ds/fixed_split/${N}/random_upper_only_splitseed${S}_subseed42_aug2_${SUF}"
    TAG="split${S}_${CFG}"
    if [[ -f "$OUT/X_train.npz" ]]; then echo "[$TAG] ya existe"; RESULTS+=("$TAG YA EXISTIA"); continue; fi
    echo "=== [$TAG] $(date '+%H:%M') -> $OUT"
    [[ "$DRY" == 1 ]] && { RESULTS+=("$TAG (dry-run)"); continue; }
    nice -n 10 python -u "$SCRIPTS/augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py" \
      --dataset_dir "$SRC" --out_dir "$OUT" --N "$N" --sampling_method random $CAP \
      --seed 42 --use_augmentation --augment_times 2 --ensure_coverage --use_safe_resume \
      2>&1 | tee "$LOGS/${TAG}.log"
    [[ -f "$OUT/X_train.npz" && -f "$OUT/X_test.npz" ]] && RESULTS+=("$TAG OK") || RESULTS+=("$TAG FALLO -> $LOGS/${TAG}.log")
  done
done

echo
echo "================ RESUMEN $(date '+%F %H:%M') ================"
printf '%s\n' "${RESULTS[@]}"
