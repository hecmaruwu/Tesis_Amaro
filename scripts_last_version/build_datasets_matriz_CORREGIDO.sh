#!/usr/bin/env bash
# =============================================================================
# build_datasets_matriz.sh - construye (solo CPU) los datasets de la matriz:
#   N x muestreo {random,fps} x fondo {cap08,nat} x aug {aug,noaug} x split-seed {1,7,21,42,100}
# Nombres canonicos (los mismos que usa inventario_datasets.py):
#   {random|fps}_upper_only_splitseed{S}_subseed42_{aug2_ALIGNED|aug2|noaug}[_NATURAL]
# Si ya existe una version previa (nombres antiguos de las corridas de hoy / multiseed), se SALTA.
#
# Desde ~/Tesis_Amaro, en tmux (no usa GPU):
#   N=12000 bash scripts_last_version/build_datasets_matriz.sh 2>&1 | tee ~/log_build_matriz_12000.log
#
# Variables (todas opcionales):
#   N=12000                 8192 o 12000
#   METHODS="random fps"    BGS="cap08 nat"    AUGS="aug noaug"    SPLITSEEDS="1 7 21 42 100"
#   DRY=1                   solo muestra lo que haria
# Orden: primero random (rapido), al final fps (mas lento). Un fallo no detiene el resto.
# v2 (30-nov): (a) NO toca un dataset que otro constructor esta armando ahora (pgrep sobre --out_dir);
#              (b) registra el codigo de salida de python (137=SIGKILL/OOM, 143=SIGTERM, 129=SIGHUP) y agrega al log (tee -a)
#                  en vez de sobrescribirlo, para no perder la evidencia de un corte anterior.
# No borra ni mueve nada. Un dataset a medias se reanuda desde _resume_cache (cada muestra se guarda atomica: *.tmp -> final).
# =============================================================================
set -u
N="${N:-12000}"
METHODS="${METHODS:-random fps}"
BGS="${BGS:-cap08 nat}"
AUGS="${AUGS:-aug noaug}"
SPLITSEEDS="${SPLITSEEDS:-1 7 21 42 100}"
DRY="${DRY:-0}"
SCRIPTS="${SCRIPTS:-scripts_last_version}"
LOGS="${LOGS:-$HOME/logs_build_matriz}"
mkdir -p "$LOGS"
export PYTHONPATH="$HOME/np1264${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
RESULTS=()
ROOT="data/Teeth_3ds/fixed_split/$N"

complete() { [[ -f "$1/X_train.npz" && -f "$1/X_val.npz" && -f "$1/X_test.npz" ]]; }

# nombres antiguos equivalentes (si existen, no se reconstruye)
legacy_names() { # method aug bg S
  local m="$1" a="$2" b="$3" S="$4"
  local nat=""; [[ "$b" == "nat" ]] && nat="_NATURAL"
  if [[ "$N" == "12000" && "$S" == "42" && "$m" == "random" && "$a" == "aug" ]]; then
    echo "random_upper_only_seed42_aug2_ALIGNED${nat}"
  fi
  if [[ "$N" == "8192" ]]; then
    # CORREGIDO 28-nov: upper_only_splitseed{S}_subseed42 NO es "sin aug" (train=2280, con aug x2): ya no cuenta como equivalente
    [[ "$m" == "random" && "$a" == "noaug" && "$b" == "cap08" && "$S" == "42" ]] && echo "random_upper_only_seed42_noaug"
    [[ "$m" == "random" && "$a" == "noaug" && "$b" == "nat"   && "$S" == 42 ]] && echo "random_upper_only_seed42_NATURAL_noaug"
    [[ "$m" == "fps" && "$a" == "aug" && "$b" == "cap08" ]] && { echo "fps_multiseed_splitseed${S}_subseed42_aug2_v1"; [[ "$S" == 42 ]] && echo "fps_upper_only_seed42_aug2"; }
    [[ "$m" == "fps" && "$a" == "noaug" && "$b" == "cap08" && "$S" == 42 ]] && echo "fps_upper_only_seed42_noaug_safe_resume"
  fi
}

for M in $METHODS; do
 for B in $BGS; do
  for A in $AUGS; do
   for S in $SPLITSEEDS; do
    SRC="data/Teeth_3ds/merged_200000_safe_excl_wisdom_upper_only_splitseed${S}"
    NAT=""; CAP="--cap_bg 0.8"; [[ "$B" == "nat" ]] && { NAT="_NATURAL"; CAP=""; }
    if [[ "$M" == "random" && "$A" == "aug" ]]; then NAME="random_upper_only_splitseed${S}_subseed42_aug2_ALIGNED${NAT}"; AUGF="--use_augmentation --augment_times 2"
    elif [[ "$M" == "random" ]]; then NAME="random_upper_only_splitseed${S}_subseed42_noaug${NAT}"; AUGF=""
    elif [[ "$A" == "aug" ]]; then NAME="fps_upper_only_splitseed${S}_subseed42_aug2${NAT}"; AUGF="--use_augmentation --augment_times 2"
    else NAME="fps_upper_only_splitseed${S}_subseed42_noaug${NAT}"; AUGF=""; fi
    TAG="${M}_${B}_${A}_split${S}"
    OUT="$ROOT/$NAME"
    skip=0
    for L in "$NAME" $(legacy_names "$M" "$A" "$B" "$S"); do complete "$ROOT/$L" && { skip=1; echo "[$TAG] ya existe ($L)"; break; }; done
    if (( skip )); then RESULTS+=("$TAG YA EXISTIA"); continue; fi
    if pgrep -f -- "augmentation_and_split.*--out_dir ${OUT}( |\$)" >/dev/null 2>&1; then
      echo "[$TAG] EN CONSTRUCCION por otro proceso: no lo toco ($OUT)"; RESULTS+=("$TAG EN_CONSTRUCCION (omitido)"); continue; fi
    if [[ ! -d "$SRC" ]]; then echo "[$TAG] falta $SRC"; RESULTS+=("$TAG OMITIDO (sin merged)"); continue; fi
    echo "=== [$TAG] $(date '+%H:%M') -> $OUT"
    [[ "$DRY" == 1 ]] && { RESULTS+=("$TAG (dry-run)"); continue; }
    nice -n 10 python -u "$SCRIPTS/augmentation_and_split_paperlike_v3_sampleo_FPS_SAFE_RESUME.py" \
      --dataset_dir "$SRC" --out_dir "$OUT" --N "$N" --sampling_method "$M" $CAP \
      --seed 42 $AUGF --ensure_coverage --use_safe_resume 2>&1 | tee -a "$LOGS/${TAG}_N${N}.log"
    rc=${PIPESTATUS[0]}
    echo "[$TAG] python termino con codigo $rc el $(date '+%F %H:%M') (137=SIGKILL/OOM, 143=SIGTERM, 129=SIGHUP)" | tee -a "$LOGS/${TAG}_N${N}.log"
    complete "$OUT" && RESULTS+=("$TAG OK") || RESULTS+=("$TAG FALLO rc=$rc -> $LOGS/${TAG}_N${N}.log")
   done
  done
 done
done

echo; echo "================ RESUMEN $(date '+%F %H:%M') ================"
printf '%s\n' "${RESULTS[@]}"
