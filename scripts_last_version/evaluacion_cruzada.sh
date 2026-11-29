#!/usr/bin/env bash
# evaluacion_cruzada.sh  --  cada best.pt evaluado sobre TODOS los tests (A, ALIGNED, noaug)
#
# POR QUÉ: el X_val y el X_test de   upper_only_surf_global_excl_wisdom_seed42_aug2 (A, desalineado, la "con aug" de la tesis),
# random_upper_only_seed42_aug2_ALIGNED   y   random_upper_only_seed42_noaug   NO son idénticos (CRC distintos: mismos
# 95 casos pero otros puntos muestreados). Comparar 0.913 (entrenado en A, evaluado en A) con 0.932 (entrenado en ALIGNED,
# evaluado en ALIGNED) mezcla dos cosas. Aquí cada modelo se evalúa sobre LOS MISMOS puntos de test, y la diferencia entre
# filas de una misma columna es solo el efecto del entrenamiento.
#
# Solo LEE outputs/ y fixed_split/. Escribe en $OUT (por defecto ~/Tesis_Amaro/inferencia_cruzada), que está fuera de ambos.
# Usa el mismo script de inferencia de la tesis (scripts_last_version/infer_test_sin_control_fondo.py): mismas clases de modelo,
# mismas métricas (gt != bg, only-bg ignoradas).
#
# USO (desde ~/Tesis_Amaro):
#   nvidia-smi                       # la GPU 1 está ocupada por D3 hasta ~08:10; usa otra GPU libre o espera
#   CUDA_VISIBLE_DEVICES=0 bash scripts_definitivos/evaluacion_cruzada.sh            # 4 modelos x 3 checkpoints x 3 tests = 36
#   MODELS="dgcnn" bash scripts_definitivos/evaluacion_cruzada.sh                    # solo DGCNN (9 evaluaciones)
#   DRY_RUN=1 bash scripts_definitivos/evaluacion_cruzada.sh                         # solo imprime los comandos
#   python scripts_definitivos/resumen_evaluacion_cruzada.py                         # tabla final (md + csv)
# Variables: ROOT, OUT, DEVICE (cuda|cpu), MODELS, DRY_RUN, FORCE=1 (recalcula lo que ya existe), PY (intérprete), INFER (script).
set -u
ROOT="${ROOT:-$HOME/Tesis_Amaro}"
OUT="${OUT:-$ROOT/inferencia_cruzada}"
DEVICE="${DEVICE:-cuda}"
MODELS="${MODELS:-dgcnn pointnet pointnetpp pntransformer}"
DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"
cd "$ROOT" || { echo "[ERROR] no existe $ROOT"; exit 1; }
export PYTHONPATH="${PYTHONPATH:-$HOME/np1264}"
INFER="${INFER:-scripts_last_version/infer_test_sin_control_fondo.py}"
PY="${PY:-python}"
FS="data/Teeth_3ds/fixed_split/8192"

declare -A DS=(
  [A]="upper_only_surf_global_excl_wisdom_seed42_aug2"      # aug DESALINEADO (la de la tesis)
  [AL]="random_upper_only_seed42_aug2_ALIGNED"              # aug ALINEADO, cap 0.8 (D2)
  [NO]="random_upper_only_seed42_noaug"                     # sin aug (la de la tesis)
)
# carpetas de las corridas (relativas a outputs/); misma semilla 42 y partición 42
declare -A RUN=(
  [dgcnn:noaug]="dgcnn/ablation_noaugmentation/exp01_random8192_bs8_lr2e4_k20_emb768_bg003_noaug_gpu1"
  [dgcnn:mis]="dgcnn/grid_pro_runner_v2_gpu1/exp06_bs8_lr2e4_k20_emb768_bg003"
  [dgcnn:al]="dgcnn/aug_aligned_check/exp05_cap08_aug2_aligned"
  [pointnet:noaug]="pointnet_classic/ablation_noaugmentation/exp03_bs16_lr3e4_do05_bg003_amp_noaug"
  [pointnet:mis]="pointnet_classic/grid_pro_runner_v1/exp03_bs16_lr3e4_do05_bg003_amp"
  [pointnet:al]="pointnet_classic/aug_aligned_check/exp03_cap08_aug2_aligned"
  [pointnetpp:noaug]="pointnetpp/ablation_noaugmentation/exp01_random8192_bs8_lr3e4_r010_020_040_ns32_noaug_gpu1"
  [pointnetpp:mis]="pointnetpp/grid_pro_runner_v2/exp04_bs8_lr3e4_r010_020_040_ns32"
  [pointnetpp:al]="pointnetpp/aug_aligned_check/exp04_cap08_aug2_aligned"
  [pntransformer:noaug]="pointnettransformer/ablation_noaugmentation/exp01_random8192_bs4_lr2e4_dm256_dep4_h8_ff512_do005_noaug_gpu1"
  [pntransformer:mis]="pointnettransformer/grid_pro_runner_v2_gpu0/exp13_bs4_lr2e4_dm256_dep4_h8_ff512_do005"
  [pntransformer:al]="pointnettransformer/aug_aligned_check/exp13_cap08_aug2_aligned"
)

n_ok=0; n_skip=0; n_fail=0
for M in $MODELS; do
  for CK in noaug mis al; do
    R="outputs/${RUN[$M:$CK]:-}"
    if [ -z "${RUN[$M:$CK]:-}" ]; then echo "[SALTA] modelo desconocido: $M"; n_skip=$((n_skip+1)); continue; fi
    if [ ! -f "$R/best.pt" ]; then echo "[SALTA] no existe $R/best.pt"; n_skip=$((n_skip+1)); continue; fi
    for TS in A AL NO; do
      if [ ! -f "$FS/${DS[$TS]}/X_test.npz" ]; then echo "[SALTA] no existe el test $FS/${DS[$TS]}"; n_skip=$((n_skip+1)); continue; fi
      DEST="$OUT/$M/${CK}__en__${TS}"
      if [ "$FORCE" != "1" ] && [ -f "$DEST/summary.json" ]; then echo "[YA EXISTE] $DEST"; n_ok=$((n_ok+1)); continue; fi
      CMD=("$PY" "$INFER" --model "$M" --ckpt "$R/best.pt" --capped_dir "$FS/${DS[$TS]}" --split test --N 8192 --device "$DEVICE" --out_dir "$DEST")
      if [ "$DRY_RUN" = "1" ]; then echo "${CMD[*]}"; continue; fi
      mkdir -p "$DEST"
      echo "[$(date +%H:%M:%S)] $M  ckpt=$CK  test=$TS"
      if "${CMD[@]}" > "$DEST/log.txt" 2>&1; then n_ok=$((n_ok+1)); else echo "   [FALLÓ] mira $DEST/log.txt"; n_fail=$((n_fail+1)); fi
    done
  done
done
echo "[FIN] hechas/ya existentes: $n_ok | saltadas: $n_skip | fallidas: $n_fail  -> $OUT"
echo "Siguiente:  python scripts_definitivos/resumen_evaluacion_cruzada.py --dir $OUT"
[ "$n_fail" = "0" ]
